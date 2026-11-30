"""Would more data help? The held-out AUC as the training set grows (#3960).

Each of 5 folds by unit trains on a share of its training units, drawn 3 times per share,
and scores its test rows. If the AUC still rises at the full set, more experiments should
sharpen the predictor, and the slope says how fast. If it is flat, the features limit it.
The scores are also given for the rows of Claude agents on pythia-70m, which is the
#7005 pilot's setting.

    uv run --extra predict python scripts/verdict_learning.py --rows verdicts.jsonl --out curve.json
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_predict import CATEGORIES, SEED, load, numeric_columns, splits  # noqa: E402

SHARES = (0.25, 0.5, 0.75, 1.0)
DRAWS = 3


def pilot_like(frame) -> list[bool]:
    """Whether each row is a Claude agent's experiment on pythia-70m, as in the pilot.

    Args:
        frame: The rows.

    Returns:
        One flag for each row.
    """
    return [
        (m == "EleutherAI/pythia-70m" and "claude" in p)
        for m, p in zip(frame.model, frame.proposer, strict=False)
    ]


@click.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--threads", default=4, show_default=True)
def main(  # long-function: the curve, one share at a time
    rows: Path, out: Path, threads: int
) -> None:
    """Score CatBoost at each share of the training units, on every row and the pilot's.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        out: The curve, as JSON.
        threads: CatBoost's threads.
    """
    from catboost import CatBoostClassifier, Pool

    # Sample units, not rows, so that a unit's attempts stay together.
    from sklearn.metrics import roc_auc_score

    frame = load(rows)
    columns = numeric_columns(frame) + list(CATEGORIES)
    like = pilot_like(frame)
    curve = []
    for share in SHARES:
        for draw in range(DRAWS if share < 1 else 1):
            rng = random.Random(SEED + draw)
            y, p, flags = [], [], []
            sizes = []
            for train, test in splits(frame)["unit"]:
                units = sorted(set(frame.unit.iloc[list(train)]))
                kept = set(rng.sample(units, max(1, int(len(units) * share))))
                rows_ = [r for r in train if frame.unit.iloc[r] in kept]
                sizes.append(len(rows_))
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
                model.fit(
                    Pool(
                        frame[columns].iloc[rows_],
                        frame.verified.iloc[rows_],
                        cat_features=list(CATEGORIES),
                    )
                )
                p += model.predict_proba(
                    Pool(frame[columns].iloc[list(test)], cat_features=list(CATEGORIES))
                )[:, 1].tolist()
                y += frame.verified.iloc[list(test)].tolist()
                flags += [like[r] for r in test]
            ys = [a for a, f in zip(y, flags, strict=False) if f]
            ps = [b for b, f in zip(p, flags, strict=False) if f]
            point = {
                "share": share,
                "draw": draw,
                "train_rows": sum(sizes) / len(sizes),
                "auc": roc_auc_score(y, p),
                "pilot_auc": roc_auc_score(ys, ps),
                "pilot_n": len(ys),
            }
            curve.append(point)
            click.echo(
                f"share {share:.2f} draw {draw}: {point['train_rows']:.0f} rows, AUC "
                f"{point['auc']:.3f}, pilot-like AUC {point['pilot_auc']:.3f} (n {len(ys)})"
            )
    out.write_text(json.dumps(curve, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
