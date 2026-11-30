"""Rank every pole of a model by experimentability, from a sweep (#3961).

The label is whether a unit's first attempt ended VERIFIED, from ``verdict_dataset.py``'s
rows. The first attempt is the random or attribution draw, so its label is not censored by
later choices. The features are the sweep's (``open-interpretability sweep``), the unit's
layer, depth and pole, and the agent family of the attempt. With the family as a feature,
one model predicts each pole's chance for each family.

It reports the AUC on held-out units for three feature sets. They are the sweep's, the
scan's of ``verdict_dataset.py`` (#3960) and the layer alone. Then it fits on every labelled
unit. It writes each pole's calibrated chance of VERIFIED for each family, and that chance
per dollar.

    uv run --extra predict python scripts/sweep_predict.py --sweep data/sweeps/<model>.jsonl \\
        --rows verdicts.jsonl --out results.json --ranking ranking.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_calibration import merged, venn_abers  # noqa: E402

SWEEP = (
    "max_activation",
    "active_share",
    "hist_mean",
    "hist_std",
    "hist_top_half",
    "token_r2",
    "position_r2",
    "frequency_correlation",
    "output_norm",
    "logit_kurtosis",
)
SCAN = (
    "max_activation",
    "token_r2",
    "position_r2",
    "frequency_correlation",
    "hist_mean",
    "hist_std",
    "hist_top_half",
    "logit_kurtosis",
    "lookahead_kl",
    "label_r2_max",
    "lens_overlap",
    "lens_cosine",
    "attribution_distance",
    "attribution_agreement",
)
FACTS = ("layer", "depth")
CATEGORIES = ("pole", "family", "model")
COST = {"claude": 1.57, "deepseek": 0.20, "meta": 0.03}  # dollars per attempt (#3960)
SEED = 3961


def family(model: str) -> str:
    """The agent family of a model name: claude, deepseek, meta or other.

    Args:
        model: The explaining model's name.

    Returns:
        The family.

    >>> family("external/claude-opus-5-5"), family("external/muse-spark-1.3")
    ('claude', 'meta')
    """
    if "claude" in model:
        return "claude"
    if "deepseek" in model:
        return "deepseek"
    return "meta" if "muse" in model else "other"


def slug(row: dict) -> str:
    """A sweep row's unit, as the registry names its folder.

    Args:
        row: A sweep row.

    Returns:
        ``<model>/L<layer>/N<neuron>-<pole>``.

    >>> slug({"model": "a/b", "layer": 2, "neuron": 7, "pole": "negative"})
    'a--b/L2/N7-negative'
    """
    return f"{row['model'].replace('/', '--')}/L{row['layer']}/N{row['neuron']}-{row['pole']}"


def load(sweeps: tuple[Path, ...], rows: Path):
    """The sweep's poles, and the labelled first attempts joined to them.

    Args:
        sweeps: The sweep files.
        rows: ``verdict_dataset.py``'s rows.

    Returns:
        ``(poles, labelled)``: two data frames. ``labelled`` has the sweep's and the scan's
        features, the label, and the family of the attempt.
    """
    import pandas as pd

    poles = pd.DataFrame([json.loads(line) for f in sweeps for line in f.read_text().splitlines()])
    poles["unit"] = [slug(r) for r in poles.to_dict("records")]
    poles["depth"] = poles.layer / poles.groupby("model").layer.transform("max").clip(lower=1)
    attempts = pd.read_json(rows, lines=True, dtype={"protocol": str})
    first = attempts[attempts.attempt == 1].copy()
    first["family"] = first.proposer.map(family)
    first = first[first.family != "other"]
    scan = first[["unit", "verified", "family", *[c for c in SCAN]]].add_prefix("scan_")
    labelled = poles.merge(scan, left_on="unit", right_on="scan_unit", how="inner")
    labelled = labelled.rename(columns={"scan_verified": "verified", "scan_family": "family"})
    return poles, labelled.reset_index(drop=True)


def columns(kind: str) -> list[str]:
    """The feature columns of one feature set.

    Args:
        kind: ``sweep``, ``scan`` or ``layer``.

    Returns:
        The columns.

    >>> columns("layer")
    ['layer', 'depth', 'pole', 'family', 'model']
    """
    base = [*FACTS, *CATEGORIES]
    if kind == "sweep":
        return [*SWEEP, *base]
    if kind == "scan":
        return [f"scan_{c}" for c in SCAN] + base
    return base


def model_of(threads: int):
    """A regularised CatBoost classifier, as #3960's tuning chose.

    Args:
        threads: CatBoost's threads.

    Returns:
        The unfitted model.
    """
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_strength=8.0,
        l2_leaf_reg=3.0,
        random_seed=SEED,
        thread_count=threads,
        verbose=False,
    )


def held_out(frame, kind: str, threads: int) -> dict:
    """The AUC and Brier score of one feature set on units held out in 5 folds.

    Args:
        frame: The labelled first attempts.
        kind: The feature set.
        threads: CatBoost's threads.

    Returns:
        The scores, and each row's held-out chance.
    """
    from catboost import Pool
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    cols = columns(kind)
    chance = [0.0] * len(frame)
    for train, test in GroupKFold(n_splits=5).split(frame, groups=frame.unit):
        # each unit has one first attempt, so grouping by unit only guards against repeats
        model = model_of(threads)
        model.fit(
            Pool(frame[cols].iloc[train], frame.verified.iloc[train], cat_features=list(CATEGORIES))
        )
        found = model.predict_proba(Pool(frame[cols].iloc[test], cat_features=list(CATEGORIES)))
        for i, p in zip(test, found[:, 1], strict=True):
            chance[i] = float(p)
    y = frame.verified.tolist()
    return {
        "auc": roc_auc_score(y, chance),
        "brier": brier_score_loss(y, chance),
        "n": len(y),
        "verified": int(sum(y)),
        "chance": chance,
    }


def deciles(frame, chance: list[float]) -> list[dict]:
    """The share of first attempts that passed, in each tenth of the held-out ranking.

    Args:
        frame: The labelled first attempts.
        chance: Each row's held-out chance.

    Returns:
        One row per tenth, highest chances first.
    """
    order = sorted(range(len(chance)), key=lambda i: -chance[i])
    size = max(1, len(order) // 10)
    out = []
    for k, start in enumerate(range(0, size * 10, size)):
        part = order[start : start + size]
        out.append(
            {
                "decile": k + 1,
                "n": len(part),
                "passed": sum(int(frame.verified.iloc[i]) for i in part) / len(part),
                "mean_chance": sum(chance[i] for i in part) / len(part),
            }
        )
    return out


def rank(poles, labelled, threads: int) -> list[dict]:
    """Each pole's calibrated chance of VERIFIED for each family, and that chance per dollar.

    The model fits on 80% of the labelled units. Venn–ABERS calibrates it on the rest.

    Args:
        poles: The sweep's poles.
        labelled: The labelled first attempts.
        threads: CatBoost's threads.

    Returns:
        One row per pole and family.
    """
    from catboost import Pool
    from sklearn.model_selection import GroupShuffleSplit

    cols = columns("sweep")
    fit, cal = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(
            labelled, groups=labelled.unit
        )
    )
    model = model_of(threads)
    model.fit(
        Pool(labelled[cols].iloc[fit], labelled.verified.iloc[fit], cat_features=list(CATEGORIES))
    )
    cal_scores = model.predict_proba(Pool(labelled[cols].iloc[cal], cat_features=list(CATEGORIES)))[
        :, 1
    ]
    out = []
    for fam, cost in COST.items():  # one prediction per family, from the same model
        frame = poles.assign(family=fam)
        raw = model.predict_proba(Pool(frame[cols], cat_features=list(CATEGORIES)))[:, 1]
        intervals = venn_abers(
            cal_scores.tolist(), labelled.verified.iloc[cal].tolist(), raw.tolist()
        )
        for unit, (p0, p1) in zip(frame.unit, intervals, strict=True):
            p = merged(p0, p1)
            out.append(
                {
                    "unit": unit,
                    "family": fam,
                    "chance": p,
                    "p0": p0,
                    "p1": p1,
                    "per_dollar": p / cost,
                }
            )
    return out


@click.command()
@click.option(
    "--sweep",
    "sweeps",
    multiple=True,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True, help="The scores, as JSON.")
@click.option(
    "--ranking", type=click.Path(path_type=Path), required=True, help="Each pole's chance."
)
@click.option("--threads", default=4, show_default=True)
def main(sweeps: tuple[Path, ...], rows: Path, out: Path, ranking: Path, threads: int) -> None:
    """Score the sweep's features on held-out units, and rank every pole.

    \f
    Args:
        sweeps: The sweep files.
        rows: ``verdict_dataset.py``'s rows.
        out: The scores.
        ranking: The ranking, one JSON row per pole and family.
        threads: CatBoost's threads.
    """
    poles, labelled = load(sweeps, rows)
    click.echo(
        f"{len(poles)} poles; {len(labelled)} labelled first attempts, "
        f"{int(labelled.verified.sum())} VERIFIED"
    )
    result: dict = {"poles": len(poles), "labelled": len(labelled), "scores": {}}
    for kind in ("sweep", "scan", "layer"):
        scores = held_out(labelled, kind, threads)
        if kind == "sweep":
            result["deciles"] = deciles(labelled, scores["chance"])
        result["scores"][kind] = {k: v for k, v in scores.items() if k != "chance"}
        click.echo(f"{kind}: AUC {scores['auc']:.3f}, Brier {scores['brier']:.4f}")
    ranked = rank(poles, labelled, threads)
    with ranking.open("w", encoding="utf-8") as fh:
        for row in ranked:
            fh.write(json.dumps(row) + "\n")
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
