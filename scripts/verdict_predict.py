"""Score cheap predictors of which experiments end VERIFIED against the registry's rates (#3960).

It reads the rows of ``scripts/verdict_dataset.py``. Each row is one experiment record, with
what was known after the unit's scan and before its agents ran. It keeps the attempts up to each
unit's first VERIFIED, as ``explain --run`` draws them. It scores each predictor on held-out
units, so a unit's attempts are never split between training and test.

- **Baselines:** the base rate, the layer alone, and ``verify_odds``'s rates by family and
  near or far miss (#7393). The rates are counted on the training folds only.
- **Logistic regression** on the numeric and one-hot features.
- **CatBoost** on the same features, with the categorical ones as categories. Then CatBoost
  with embeddings of the texts too, at the maintainer's direction. The texts are the
  activating tokens, the promoted tokens, and the earlier attempt's hypothesis and notes.
  Each embedding group is also left out once, to measure what it adds.

There are three splits: 5 folds grouped by unit, one model held out at a time, and time.
In the time split, the oldest 80% train and the newest 20% test. It reports the AUC, the
Brier score and the log loss of each. It writes each row's held-out prediction too.

    uv run --extra predict python scripts/verdict_predict.py \\
        --rows verdicts.jsonl --out results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

CATEGORIES = ("model", "kind", "protocol", "proposer", "reviewer", "selection", "prev_status")
AGENTS = ("proposer", "reviewer")  # left out to see what the unit alone predicts
TEXTS = ("activating_text", "promoted_text", "prev_text")
EMBEDDER = (
    "sentence-transformers/all-MiniLM-L6-v2"  # openinterpretability.crossmodel.concept_map.EMBEDDER
)
NEAR = 0.8  # verify_odds.NEAR
PRIOR = 5.0  # verify_odds.PRIOR_WEIGHT
SEED = 3960


def load(rows: Path):
    """The dataset's rows up to each unit's first VERIFIED, oldest first.

    Args:
        rows: The JSONL file of ``verdict_dataset.py``.

    Returns:
        A data frame.
    """
    import pandas as pd
    # A run draws a unit until its first pass, so later attempts are out.

    frame = pd.read_json(rows, lines=True, dtype={"protocol": str})
    frame = frame[frame.after_verified == 0].copy()
    frame["prev_text"] = (
        frame.prev_hypothesis.fillna("") + " " + frame.prev_notes.fillna("")
    ).str.strip()
    frame["family"] = frame.kind.map(
        lambda k: (
            "neuron" if str(k).startswith("pole") else ("head" if k == "attn_head" else "other")
        )
    )
    frame["stratum"] = [
        ("first" if s == "none" else ("near" if (a or 0) >= NEAR else "far"))
        for s, a in zip(frame.prev_status, frame.prev_balanced_accuracy, strict=False)
    ]
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    for c in CATEGORIES:
        frame[c] = frame[c].fillna("unknown").astype(str)
    return frame


def numeric_columns(frame) -> list[str]:
    """The numeric feature columns: every number but the label, the attempt flags and ids.

    Args:
        frame: The rows.

    Returns:
        The column names.
    """
    skip = {"verified", "after_verified"}
    return [
        c
        for c in frame.columns
        if c not in skip and frame[c].dtype.kind in "fiub" and not c.startswith("_")
    ]


def odds_rates(train, test):
    """``verify_odds``'s chance for each test row, counted on the training rows (#7393).

    Args:
        train: The training rows.
        test: The test rows.

    Returns:
        The chance of each test row, at least 0.1, as ``verify_odds.FLOOR``.
    """
    out = []
    for fam, stratum in zip(test.family, test.stratum, strict=False):
        own = train[train.family == fam]
        base = own.verified.mean() if len(own) else 0.5
        cell = own[own.stratum == stratum]
        out.append(max(0.1, (cell.verified.sum() + PRIOR * base) / (len(cell) + PRIOR)))
    return out


def embed(frame, column: str, cache: Path):
    """The embedding of each row's text in ``column``, cached on disk by the text.

    Args:
        frame: The rows.
        column: A text column.
        cache: A folder for the cached embeddings.

    Returns:
        A list with one vector (a list of floats) for each row.
    """
    import numpy as np
    # Embedding is the slow step, so each text is embedded once and cached.

    cache.mkdir(parents=True, exist_ok=True)
    texts = frame[column].fillna("").astype(str).tolist()
    unique = sorted(set(texts))
    path = cache / f"{column}.npz"
    known = {}
    if path.exists():
        saved = np.load(path, allow_pickle=True)
        known = dict(zip(saved["texts"].tolist(), saved["vectors"], strict=False))
    missing = [t for t in unique if t not in known]
    if missing:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDER, device="cpu")
        vectors = model.encode(missing, batch_size=64, show_progress_bar=False)
        for t, v in zip(missing, vectors, strict=True):
            known[t] = v
        np.savez(
            path, texts=np.array(list(known), dtype=object), vectors=np.stack(list(known.values()))
        )
    return [known[t].tolist() for t in texts]


def splits(frame):
    """The three held-out splits: by unit (5 folds), by model, and by time.

    Args:
        frame: The rows, oldest first.

    Returns:
        ``{split: [(train index, test index), ...]}``.
    """
    from sklearn.model_selection import GroupKFold

    by_unit = list(GroupKFold(n_splits=5).split(frame, groups=frame.unit))
    by_model = [
        ((frame.model != m).to_numpy().nonzero()[0], (frame.model == m).to_numpy().nonzero()[0])
        for m in sorted(frame.model.unique())
    ]
    cut = int(len(frame) * 0.8)
    late_units = set(frame.unit.iloc[cut:])
    train = [i for i in range(cut) if frame.unit.iloc[i] not in late_units]  # no unit in both
    return {"unit": by_unit, "model": by_model, "time": [(train, list(range(cut, len(frame))))]}


def scores(y, p) -> dict:
    """The AUC, the Brier score and the log loss of predictions ``p`` for labels ``y``.

    Args:
        y: The labels, 1 for VERIFIED.
        p: The predicted chances.

    Returns:
        The scores, or the AUC as None when ``y`` has one class.
    """
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    p = [min(max(x, 1e-6), 1 - 1e-6) for x in p]
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else None
    return {
        "auc": auc,
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "n": len(y),
        "verified": int(sum(y)),
    }


class Predictors:
    """The predictors, each fitted on training rows and scored on test rows."""

    def __init__(self, frame, embeddings: dict, threads: int):
        """Hold the rows, their embeddings and the threads CatBoost may use.

        Args:
            frame: The rows.
            embeddings: ``{column: vectors}``, one vector for each row.
            threads: CatBoost's thread count.
        """
        self.frame, self.embeddings, self.threads = frame, embeddings, threads
        self.numeric = numeric_columns(frame)

    def base_rate(self, train, test):
        """The training rows' VERIFIED share, for every test row.

        Args:
            train: The training rows.
            test: The test rows.
        """
        return [self.frame.verified.iloc[train].mean()] * len(test)

    def layer(self, train, test):
        """The VERIFIED share of the training rows at the same model and relative depth.

        Args:
            train: The training rows.
            test: The test rows.
        """
        f = self.frame
        bins = (f.depth.fillna(0) * 4).clip(upper=3).astype(int).astype(str) + f.model
        rates = f.iloc[train].groupby(bins.iloc[train]).verified.mean()
        base = f.verified.iloc[train].mean()
        return [rates.get(b, base) for b in bins.iloc[test]]

    def odds(self, train, test):
        """``verify_odds``'s stratified rates, counted on the training rows.

        Args:
            train: The training rows.
            test: The test rows.
        """
        return odds_rates(self.frame.iloc[train], self.frame.iloc[test])

    def logistic(self, train, test):
        """Logistic regression on the numeric features and the one-hot categories.

        Args:
            train: The training rows.
            test: The test rows.
        """
        import pandas as pd
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        x = pd.get_dummies(self.frame[self.numeric + list(CATEGORIES)], columns=list(CATEGORIES))
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=2000),
        )
        model.fit(x.iloc[train], self.frame.verified.iloc[train])
        return model.predict_proba(x.iloc[test])[:, 1].tolist()

    def catboost(self, train, test, texts=(), drop=()):
        """CatBoost on the numeric and categorical features, with ``texts`` embedded.

        Args:
            train: The training rows.
            test: The test rows.
            texts: The text columns whose embeddings are features.
            drop: Category columns to leave out.

        Returns:
            The predicted chance of each test row.
        """
        import pandas as pd

        # The categories go in as categories, so CatBoost uses its ordered target statistics.
        from catboost import CatBoostClassifier, Pool

        cats = [c for c in CATEGORIES if c not in drop]
        x = self.frame[self.numeric + cats].copy()
        for column in texts:
            x[column] = pd.Series(self.embeddings[column], index=x.index)

        def pool(rows):
            """A CatBoost pool of the rows.

            Args:
                rows: The rows to pool.
            """
            return Pool(
                x.iloc[rows],
                self.frame.verified.iloc[rows],
                cat_features=cats,
                embedding_features=list(texts) or None,
            )

        model = CatBoostClassifier(
            iterations=600,
            depth=6,
            learning_rate=0.05,
            random_seed=SEED,
            thread_count=self.threads,
            verbose=False,
        )
        model.fit(pool(train))
        return model.predict_proba(pool(test))[:, 1].tolist()


def predictors(p: Predictors) -> dict:
    """The predictors to compare, by name.

    Args:
        p: The fitted-on-demand predictors.

    Returns:
        ``{name: function(train, test)}``.
    """
    every = TEXTS
    out = {
        "base_rate": p.base_rate,
        "layer": p.layer,
        "verify_odds": p.odds,
        "logistic": p.logistic,
        "catboost": p.catboost,
        "catboost_embeddings": lambda tr, te: p.catboost(tr, te, every),
        "catboost_embeddings_no_agents": lambda tr, te: p.catboost(tr, te, every, AGENTS),
    }
    for left in TEXTS:
        out[f"catboost_embeddings_without_{left}"] = _without(
            p, tuple(t for t in every if t != left)
        )
    return out


def _without(p: Predictors, kept: tuple[str, ...]):
    """CatBoost with only the ``kept`` embeddings, as a function of the rows.

    Args:
        p: The predictors.
        kept: The text columns whose embeddings are features.

    Returns:
        ``function(train, test)``.
    """
    return lambda train, test: p.catboost(train, test, kept)


@click.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True, help="The results JSON.")
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=Path(".cache/verdict-embeddings"),
    show_default=True,
    help="Where the text embeddings are cached.",
)
@click.option("--threads", default=4, show_default=True, help="CatBoost's threads.")
@click.option("--only", multiple=True, help="Run only these predictors.")
def main(rows: Path, out: Path, cache: Path, threads: int, only: tuple[str, ...]) -> None:
    """Score each predictor on every split, and write the scores and held-out predictions.

    \f
    Args:
        rows: The dataset.
        out: The results file.
        cache: The embeddings' cache.
        threads: CatBoost's threads.
        only: The predictors to run; all with none.
    """
    frame = load(rows)
    # Every predictor runs on the same folds, so their scores compare.
    embeddings = {c: embed(frame, c, cache) for c in TEXTS}
    chosen = {
        k: v
        for k, v in predictors(Predictors(frame, embeddings, threads)).items()
        if not only or k in only
    }
    results: dict = {
        "rows": len(frame),
        "verified": int(frame.verified.sum()),
        "scores": {},
        "held_out": {},
    }
    for split, folds in splits(frame).items():
        for name, fit in chosen.items():
            y, p, index = [], [], []
            for train, test in folds:
                p += fit(list(train), list(test))
                y += frame.verified.iloc[list(test)].tolist()
                index += list(test)
            results["scores"].setdefault(split, {})[name] = scores(y, p)
            if split == "unit":
                results["held_out"][name] = dict(zip(map(int, index), p, strict=False))
            s = results["scores"][split][name]
            click.echo(
                f"{split:5} {name:42} AUC {s['auc'] or float('nan'):.3f}  "
                f"Brier {s['brier']:.4f}  n {s['n']}"
            )
    results["held_out_rows"] = frame[["unit", "model", "attempt", "verified"]].to_dict("records")
    out.write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
