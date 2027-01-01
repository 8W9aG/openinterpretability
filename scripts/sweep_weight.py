"""Knowledge-uncertainty weighting of the sweep ranking (#8225)."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_predict import CATEGORIES, SEED, _predict_units, _training_frame, columns  # noqa: E402
from verdict_calibration import MEMBERS, ensemble_summary, regularised_model  # noqa: E402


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
    # Raw weights show the direct scale; relative weights keep the weight independent of scale.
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
