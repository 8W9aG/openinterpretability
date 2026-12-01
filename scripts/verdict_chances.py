"""Each pilot attempt's predicted chance of VERIFIED, from records older than the pilot (#3960).

``scripts/replay_draws.py replay --chances`` reads the output. The model is
``verdict_predict.py``'s CatBoost, fitted only on the attempts whose verdicts came before
``--before``, so it never saw the pilot's records. Its prediction for each later attempt on a
pythia-70m unit uses only what was known before that attempt's agents ran.

    uv run --extra predict python scripts/verdict_chances.py --rows verdicts.jsonl \\
        --before 2026-11-27T14:27:00Z --out chances.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_predict import CATEGORIES, SEED, load, numeric_columns  # noqa: E402


@click.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--before", required=True, help="Fit on verdicts before this ISO time in UTC.")
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--threads", default=4, show_default=True)
@click.option(
    "--calibrated",
    is_flag=True,
    help="Write [p, alpha, beta] for each attempt: a regularised model like the tuned "
    "ones, Venn-ABERS on a held-out 20% of the units, and the Beta of "
    "verdict_calibration.py, its variance times --widen.",
)
@click.option(
    "--widen", default=1.0, show_default=True, help="--calibrated: the Beta's variance factor."
)
@click.option(
    "--drift",
    default=0.0,
    show_default=True,
    help="--calibrated: a standard deviation added for drift in time. The time split's "
    "calibration error was about 0.1.",
)
@click.option(
    "--eventual",
    is_flag=True,
    help="Predict whether the unit verifies at this attempt or a later one, not at "
    "this one. It trains on settled units only: VERIFIED, or 3 attempts or more.",
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(
    rows: Path,
    before: str,
    model_name: str,
    threads: int,
    calibrated: bool,
    widen: float,
    drift: float,
    eventual: bool,
    out: Path,
) -> None:
    """Fit on the attempts before BEFORE, and predict the later attempts of MODEL's units.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        before: The pilot's start.
        model_name: The pilot's model.
        threads: CatBoost's threads.
        calibrated: Write the calibrated probability and its Beta for each attempt.
        widen: The factor on the Beta's variance.
        drift: The standard deviation added to the Beta for drift.
        eventual: Label each attempt by whether its unit verifies at it or later.
        out: ``{slug: [chance of each attempt after BEFORE, in order]}``, as JSON. With
            ``calibrated``, each chance is ``[p, alpha, beta]``.
    """
    from catboost import CatBoostClassifier, Pool

    frame = load(rows)
    if eventual:
        frame = eventual_labels(frame)
    stamp = frame.timestamp.astype(str).str.replace(" ", "T")
    old = (stamp < before.rstrip("Z")).to_numpy()
    late = (~old) & (frame.model == model_name).to_numpy()
    if eventual:
        old = old & frame.settled.to_numpy()  # a unit still in progress has no known end
    columns = numeric_columns(frame) + list(CATEGORIES)
    if calibrated:
        chances = _calibrated(frame, old, late, columns, threads, widen, drift)
        out.write_text(json.dumps(chances, indent=1) + "\n", encoding="utf-8")
        click.echo(
            f"calibrated {sum(map(len, chances.values()))} attempts on {len(chances)} units "
            f"-> {out}"
        )
        return
    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        random_seed=SEED,
        thread_count=threads,
        verbose=False,
    )
    model.fit(Pool(frame.loc[old, columns], frame.verified[old], cat_features=list(CATEGORIES)))
    chance = model.predict_proba(Pool(frame.loc[late, columns], cat_features=list(CATEGORIES)))[
        :, 1
    ]
    chances: dict[str, list[float]] = {}
    for unit, p in zip(frame.unit[late], chance, strict=False):
        chances.setdefault(unit, []).append(round(float(p), 4))
    out.write_text(json.dumps(chances, indent=1) + "\n", encoding="utf-8")
    click.echo(
        f"fitted on {int(old.sum())} attempts; predicted {int(late.sum())} attempts on "
        f"{len(chances)} units -> {out}"
    )


def eventual_labels(frame):
    """Relabel each attempt: 1 if its unit verifies at this attempt or a later one.

    A unit is settled when it verified, or failed 3 attempts or more. Only a settled unit's
    label is known, so only settled units train the model.

    Args:
        frame: ``verdict_predict.load``'s rows, up to each unit's first VERIFIED.

    Returns:
        The rows, with ``verified`` relabelled and a ``settled`` column.

    Examples:
        >>> import pandas as pd
        >>> f = pd.DataFrame({"unit": ["a", "a", "b"], "attempt": [1, 2, 1], "verified": [0, 1, 0]})
        >>> out = eventual_labels(f)
        >>> out.verified.tolist(), out.settled.tolist()
        ([1, 1, 0], [True, True, False])
    """
    frame = frame.copy()
    ever = frame.groupby("unit").verified.transform("max")
    tries = frame.groupby("unit").attempt.transform("max")
    frame["verified"] = ever.astype(
        int
    )  # rows stop at the first VERIFIED, so every row is before it
    frame["settled"] = (ever == 1) | (tries >= 3)
    return frame


def _calibrated(  # long-function: fit, calibrate and predict, step by step
    frame, old, late, columns, threads: int, widen: float, drift: float
) -> dict:
    """Each late attempt's Venn-ABERS probability and Beta, from a model fitted on ``old``.

    Args:
        frame: The rows.
        old: The rows to fit and calibrate on, as a mask.
        late: The rows to predict, as a mask.
        columns: The features.
        threads: CatBoost's threads.
        widen: The factor on the Beta's variance.
        drift: The standard deviation added for drift.

    Returns:
        ``{unit: [[p, alpha, beta], ...]}``, in the order of the attempts.
    """
    import numpy as np

    # Venn-ABERS needs a calibration set that the model didn't train on.
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import GroupShuffleSplit
    from verdict_calibration import MEMBERS, beta_of, merged, venn_abers

    rows = np.flatnonzero(old)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_i, cal_i = next(split.split(rows, groups=frame.unit.iloc[rows]))
    fit, cal, test = rows[fit_i], rows[cal_i], np.flatnonzero(late)

    def pool(index, labelled=True):
        """A CatBoost pool of the rows.

        Args:
            index: The rows to pool.
            labelled: Whether the pool carries the labels.
        """
        return Pool(
            frame[columns].iloc[index],
            frame.verified.iloc[index] if labelled else None,
            cat_features=list(CATEGORIES),
        )

    model = CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_strength=8.0,
        l2_leaf_reg=3.0,
        random_seed=SEED,
        thread_count=threads,
        posterior_sampling=True,
        verbose=False,
    )
    model.fit(pool(fit))
    raw = model.predict_proba(pool(test, False))[:, 1]
    logits = np.asarray(
        model.virtual_ensembles_predict(
            pool(test, False), prediction_type="VirtEnsembles", virtual_ensembles_count=MEMBERS
        )
    )[:, :, 0]
    spread = (1 / (1 + np.exp(-logits))).var(axis=1)
    cal_scores = model.predict_proba(pool(cal, False))[:, 1].tolist()
    intervals = venn_abers(cal_scores, frame.verified.iloc[cal].tolist(), raw.tolist())
    out: dict[str, list] = {}
    for k, row in enumerate(test):
        p0, p1 = intervals[k]
        p = merged(p0, p1)
        a, b = beta_of(p, widen * (((p1 - p0) / 4) ** 2 + float(spread[k])) + drift**2)
        out.setdefault(frame.unit.iloc[row], []).append([round(p, 4), round(a, 3), round(b, 3)])
    return out


if __name__ == "__main__":
    sys.exit(main())
