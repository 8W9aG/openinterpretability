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
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_calibration import (  # noqa: E402
    MEMBERS,
    ece,
    ensemble_summary,
    merged,
    regularised_model,
    venn_abers,
)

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


def load_stops(draws: tuple[Path, ...]) -> set[str]:
    """Return unique MLP neuron pole slugs that stopped dead or default-on (#8113).

    Args:
        draws: Directories holding draw or stop JSON records (for example, ``wiki/draws``).

    Returns:
        Unit slugs in registry folder format.
    """
    units: set[str] = set()
    for root in draws:
        for path in sorted(root.rglob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            ident = record.get("identifier", {})
            if ident.get("kind") != "mlp_neuron_pole":
                continue
            if record.get("outcome") not in ("dead", "default_on"):
                continue
            units.add(
                f"{ident['model_name'].replace('/', '--')}/L{ident['layer']}"
                f"/N{ident['neuron_idx']}-{ident['pole']}"
            )
    return units


def load(sweeps: tuple[Path, ...], rows: Path, draws: tuple[Path, ...] = ()):
    """The sweep's poles, and the labelled first attempts (plus optional stops) joined to them.

    Args:
        sweeps: The sweep files.
        rows: ``verdict_dataset.py``'s rows.
        draws: Optional draw/stop directories whose dead/default-on poles join as negative labels.

    Returns:
        ``(poles, labelled)``: two data frames. ``labelled`` has the sweep's and the scan's
        features, the label, ``stopped``, and the family of the attempt.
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
    labelled["stopped"] = False
    if draws:
        # Join dead/default-on poles not already audited as negative labels (#8113).
        stop_units = load_stops(draws) - set(labelled.unit)
        stop_rows = poles[poles.unit.isin(stop_units)].copy()
        if not stop_rows.empty:
            stop_rows["verified"] = 0
            stop_rows["family"] = next(iter(COST))
            stop_rows["stopped"] = True
            labelled = pd.concat([labelled, stop_rows], ignore_index=True)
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
    return regularised_model(SEED, threads)


def _training_frame(frame):
    """Expand stopped poles across all agent families at unit total weight (#8113).

    Args:
        frame: Training fold with a boolean ``stopped`` column.

    Returns:
        Data frame with an added ``_weight`` column.
    """
    import pandas as pd

    audited = frame[~frame.stopped].assign(_weight=1.0)
    stopped = frame[frame.stopped]
    if stopped.empty:
        return audited
    # Dead/default-on stops fail before any family runs, so split weight 1.0 across all families.
    weight = 1.0 / len(COST)
    expanded = [stopped.assign(family=fam, _weight=weight) for fam in COST]
    return pd.concat([audited, *expanded], ignore_index=True)


def _predict_units(model, frame, cols: list[str]) -> list[float]:
    """Predict VERIFIED probability per unit, averaging over families for stopped poles (#8113).

    Args:
        model: Fitted CatBoost classifier.
        frame: Evaluation fold with a boolean ``stopped`` column.
        cols: Feature column names.

    Returns:
        Predicted probabilities aligned with ``frame``.
    """
    from catboost import Pool

    cats = list(CATEGORIES)
    p_aud = model.predict_proba(Pool(frame[cols], cat_features=cats))[:, 1]
    if not frame.stopped.any():
        return [float(p) for p in p_aud]
    p_stop = sum(
        model.predict_proba(Pool(frame.assign(family=fam)[cols], cat_features=cats))[:, 1]
        for fam in COST
    ) / len(COST)
    return [
        float(ps if is_stop else pa)
        for is_stop, pa, ps in zip(frame.stopped, p_aud, p_stop, strict=True)
    ]


def held_out(frame, kind: str, threads: int) -> dict:
    """The AUC, Brier and ECE of one feature set on units held out in 5 folds.

    Args:
        frame: The labelled first attempts (and optional stop rows).
        kind: The feature set.
        threads: CatBoost's threads.

    Returns:
        The scores, and each row's held-out chance.
    """
    from catboost import Pool
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    work = frame[~frame.stopped].reset_index(drop=True) if kind == "scan" else frame
    cols = columns(kind)
    chance = [0.0] * len(work)
    for train, test in GroupKFold(n_splits=5).split(work, groups=work.unit):
        # each unit has one first attempt, so grouping by unit only guards against repeats
        fit_df = _training_frame(work.iloc[train])
        model = model_of(threads)
        model.fit(
            Pool(
                fit_df[cols],
                fit_df.verified,
                cat_features=list(CATEGORIES),
                weight=fit_df._weight,
            )
        )
        found = _predict_units(model, work.iloc[test], cols)
        for i, p in zip(test, found, strict=True):
            chance[i] = p
    y = work.verified.tolist()
    result = {
        "auc": roc_auc_score(y, chance),
        "brier": brier_score_loss(y, chance),
        "ece": ece(y, chance),
        "n": len(y),
        "verified": int(sum(y)),
        "stopped": int(work.stopped.sum()),
        "chance": chance,
    }
    if work.stopped.any():
        mask = (~work.stopped).tolist()
        y_aud = [yi for yi, m in zip(y, mask, strict=True) if m]
        p_aud = [pi for pi, m in zip(chance, mask, strict=True) if m]
        result["audited_auc"] = roc_auc_score(y_aud, p_aud)
        result["audited_brier"] = brier_score_loss(y_aud, p_aud)
    return result


def weighted(chance: list[float], knowledge: list[float], strength: float = 1.0) -> list[float]:
    """The calibrated chance weighted towards poles with high knowledge uncertainty.

    Args:
        chance: Each pole's calibrated chance of a pass.
        knowledge: Each pole's independent-ensemble knowledge uncertainty, in nats.
        strength: How much the knowledge uncertainty lifts the chance.

    Returns:
        ``chance * (1 + strength * knowledge)`` for each pole.

    >>> [round(x, 3) for x in weighted([0.2, 0.2], [0.0, 0.5])]
    [0.2, 0.3]
    """
    return [p * (1 + strength * u) for p, u in zip(chance, knowledge, strict=True)]


def knowledge_of(frame, threads: int) -> list[float]:
    """Each held-out first attempt's independent-ensemble knowledge uncertainty.

    Args:
        frame: The labelled first attempts (and optional stop rows).
        threads: CatBoost's threads.

    Returns:
        One knowledge uncertainty, in nats, for each row.
    """
    from catboost import Pool
    from sklearn.model_selection import GroupKFold

    cols = columns("sweep")
    knowledge = [0.0] * len(frame)
    for train, test in GroupKFold(n_splits=5).split(frame, groups=frame.unit):
        fit_df = _training_frame(frame.iloc[train])
        member_probs = []
        for k in range(MEMBERS):
            # Each member is a separate fit with its own seed, as #8225 tests.
            model = regularised_model(SEED + 1 + k, threads)
            model.fit(
                Pool(
                    fit_df[cols],
                    fit_df.verified,
                    cat_features=list(CATEGORIES),
                    weight=fit_df._weight,
                )
            )
            member_probs.append(_predict_units(model, frame.iloc[test], cols))
        for i, idx in enumerate(test):
            chances = [member_probs[m][i] for m in range(MEMBERS)]
            knowledge[idx] = ensemble_summary(chances)["knowledge"]
    return knowledge


def weight_results(frame, chance: list[float], knowledge: list[float]) -> dict:
    """Ranking scores on held-out units as the knowledge weight grows.

    ``raw`` uses knowledge in nats directly. ``relative`` divides each knowledge by the
    median held-out knowledge, so the weight does not depend on the scale of the estimate.

    Args:
        frame: The labelled first attempts.
        chance: Each row's calibrated chance of a pass.
        knowledge: Each row's independent-ensemble knowledge uncertainty.

    Returns:
        A dict with the knowledge summary and one score row per mode and strength. Each
        row has AUC, top-decile pass rate, top-decile mean knowledge and mean chance.
    """
    from sklearn.metrics import roc_auc_score

    y = frame.verified.tolist()
    median = statistics.median(knowledge)
    summary = {
        "mean": statistics.mean(knowledge),
        "median": median,
        "max": max(knowledge),
    }
    rows = []
    specs = (
        ("none", 0.0, chance),
        ("raw", 1.0, weighted(chance, knowledge, 1.0)),
        ("raw", 4.0, weighted(chance, knowledge, 4.0)),
        ("relative", 0.5, weighted(chance, [u / median for u in knowledge], 0.5)),
        ("relative", 1.0, weighted(chance, [u / median for u in knowledge], 1.0)),
        ("relative", 2.0, weighted(chance, [u / median for u in knowledge], 2.0)),
        ("relative", 4.0, weighted(chance, [u / median for u in knowledge], 4.0)),
    )
    for mode, strength, score in specs:
        order = sorted(range(len(score)), key=lambda i: -score[i])
        size = max(1, len(order) // 10)
        top = order[:size]
        rows.append(
            {
                "mode": mode,
                "strength": strength,
                "auc": roc_auc_score(y, score),
                "top_decile_rate": sum(y[i] for i in top) / size,
                "top_decile_knowledge": sum(knowledge[i] for i in top) / size,
                "top_decile_chance": sum(chance[i] for i in top) / size,
                "top_decile_n": size,
                "n": len(y),
                "verified": int(sum(y)),
            }
        )
    return {"knowledge": summary, "scores": rows}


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
    fit_df = _training_frame(labelled.iloc[fit])
    model = model_of(threads)
    model.fit(
        Pool(fit_df[cols], fit_df.verified, cat_features=list(CATEGORIES), weight=fit_df._weight)
    )
    cal_scores = _predict_units(model, labelled.iloc[cal], cols)
    out = []
    for fam, cost in COST.items():  # one prediction per family, from the same model
        frame = poles.assign(family=fam)
        raw = model.predict_proba(Pool(frame[cols], cat_features=list(CATEGORIES)))[:, 1]
        intervals = venn_abers(cal_scores, labelled.verified.iloc[cal].tolist(), raw.tolist())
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
@click.option(
    "--draws",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Draw/stop folders (for example, wiki/draws) to include as negative labels (#8113).",
)
@click.option("--out", type=click.Path(path_type=Path), required=True, help="The scores, as JSON.")
@click.option(
    "--ranking", type=click.Path(path_type=Path), required=True, help="Each pole's chance."
)
@click.option(
    "--weight-knowledge",
    is_flag=True,
    help="Test knowledge-uncertainty weighting on held-out units (#8225).",
)
@click.option("--threads", default=4, show_default=True)
def main(
    sweeps: tuple[Path, ...],
    rows: Path,
    draws: tuple[Path, ...],
    out: Path,
    ranking: Path,
    weight_knowledge: bool,
    threads: int,
) -> None:
    """Score the sweep's features on held-out units, and rank every pole.

    \f
    Args:
        sweeps: The sweep files.
        rows: ``verdict_dataset.py``'s rows.
        draws: Optional draw/stop directories whose dead/default-on poles join as negative labels.
        out: The scores.
        ranking: The ranking, one JSON row per pole and family.
        weight_knowledge: Whether to test knowledge-uncertainty weighting on held-out units.
        threads: CatBoost's threads.
    """
    poles, labelled = load(sweeps, rows, draws)
    n_stops = int(labelled.stopped.sum())
    click.echo(
        f"{len(poles)} poles; {len(labelled)} labelled units "
        f"({int(labelled.verified.sum())} VERIFIED, {n_stops} stopped)"
    )
    result: dict = {
        "poles": len(poles),
        "labelled": len(labelled),
        "stopped": n_stops,
        "scores": {},
    }
    for kind in ("sweep", "scan", "layer"):
        # Score each feature set on held-out units before fitting the full ranking model.
        scores = held_out(labelled, kind, threads)
        if kind == "sweep":
            result["deciles"] = deciles(labelled, scores["chance"])
            if weight_knowledge:
                knowledge = knowledge_of(labelled, threads)
                result["weighting"] = weight_results(labelled, scores["chance"], knowledge)
        result["scores"][kind] = {k: v for k, v in scores.items() if k != "chance"}
        click.echo(
            f"{kind}: AUC {scores['auc']:.3f}, Brier {scores['brier']:.4f}, ECE {scores['ece']:.4f}"
        )
        if kind == "sweep" and weight_knowledge:
            click.echo(
                "  knowledge median "
                f"{result['weighting']['knowledge']['median']:.4f}, "
                f"max {result['weighting']['knowledge']['max']:.4f}"
            )
            for row in result["weighting"]["scores"]:
                click.echo(
                    f"  weight {row['mode']} {row['strength']}: AUC {row['auc']:.3f}, "
                    f"top-decile rate {row['top_decile_rate']:.3f}, "
                    f"top-decile knowledge {row['top_decile_knowledge']:.4f}"
                )
    ranked = rank(poles, labelled, threads)
    with ranking.open("w", encoding="utf-8") as fh:
        for row in ranked:
            fh.write(json.dumps(row) + "\n")
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
