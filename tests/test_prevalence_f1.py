"""The arithmetic and the rows behind docs/analyses/prevalence-f1.md (issue #14537)."""

import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from prevalence_f1 import (  # noqa: E402
    analyse,
    depth,
    f1_at,
    f1_interval,
    precision_at,
    quartiles,
    row,
    summary,
)

from openinterpretability.core.analysis.explanation import JudgeScore, ScoredWindow  # noqa: E402
from openinterpretability.core.schemas import ReviewPolicy  # noqa: E402


def window(label: bool, judged: bool | None) -> ScoredWindow:
    """A detection window with a label and the judge's answer."""
    return ScoredWindow(text="", tokens=[], activations=[], label=label, judged=judged)


def record(share_scale: float | None = None):
    """A record stand-in with what :func:`row` reads."""
    hist = None if share_scale is None else SimpleNamespace(share_at_least=lambda x: 0.02)
    sub = SimpleNamespace(
        identifier=SimpleNamespace(slug="m/L1/N2+", model_name="m", layer=1),
        activation_histogram=hist,
        max_activation=share_scale,
    )
    verdict = SimpleNamespace(timestamp=datetime(2026, 12, 19, tzinfo=UTC), status="VERIFIED")
    return SimpleNamespace(submission=sub, verdict=verdict)


def scores(windows, candidate=100, active=10, weighted=None):
    """A scores stand-in with detection windows and window counts."""
    det = JudgeScore(
        balanced_accuracy=0.5,
        true_positive_rate=None,
        false_positive_rate=None,
        recall_by_quantile=[],
        weighted_specificity=weighted,
    )
    return SimpleNamespace(
        detection_windows=windows,
        candidate_windows=candidate,
        active_windows=active,
        detection=det,
        judge_model="j",
    )


# 3 of 4 active windows found, 1 of 4 inactive ones called active; one unanswered.
GOOD = [window(True, True)] * 3 + [window(True, False), window(False, True)]
GOOD += [window(False, False)] * 3 + [window(True, None)]


def test_precision_follows_eq8():
    assert precision_at(0.75, 0.25, 0.1) == pytest.approx(0.075 / (0.075 + 0.225))
    assert precision_at(1.0, 0.0, 0.01) == 1.0


def test_f1_of_always_active_is_two_pi_over_one_plus_pi():
    for pi in (0.001, 0.3, 0.9):
        assert f1_at(1.0, 1.0, pi) == pytest.approx(2 * pi / (1 + pi))


def test_f1_interval_brackets_the_point_and_narrows_with_more_windows():
    lo, hi = f1_interval(15, 25, 5, 25, 0.05)
    assert lo < f1_at(0.6, 0.2, 0.05) < hi
    lo2, hi2 = f1_interval(150, 250, 50, 250, 0.05)
    assert lo < lo2 and hi2 < hi


def test_row_counts_answered_windows_at_window_prevalence():
    r = row(record(), scores(GOOD), ReviewPolicy())
    assert (r["n_pos"], r["n_neg"], r["tp"], r["fp"]) == (4, 4, 3, 1)
    assert r["tpr"] == 0.75 and r["fpr"] == 0.25 and not r["fpr_weighted"]
    assert r["pi_window"] == 0.1
    assert r["balanced_accuracy"] == 0.75
    assert r["precision"] == pytest.approx(precision_at(0.75, 0.25, 0.1))
    assert r["f1"] == pytest.approx(f1_at(0.75, 0.25, 0.1))
    assert r["f1_lo"] < r["f1"] < r["f1_hi"]
    assert r["f1_always"] == pytest.approx(0.2 / 1.1)
    assert r["pi_token"] is None and r["f1_token"] is None
    assert (r["slug"], r["model"], r["layer"], r["status"], r["judge"]) == (
        "m/L1/N2+", "m", 1, "VERIFIED", "j",
    )  # fmt: skip


def test_row_uses_the_scan_token_share_when_it_has_one():
    r = row(record(share_scale=2.0), scores(GOOD), ReviewPolicy())
    assert r["pi_token"] == 0.02
    assert r["f1_token"] == pytest.approx(f1_at(0.75, 0.25, 0.02))


def test_row_uses_the_weighted_fpr_of_an_importance_draw():
    r = row(record(), scores(GOOD, weighted=0.9), ReviewPolicy())
    assert r["fpr_weighted"] and r["fpr"] == pytest.approx(0.1)
    assert r["fp"] == 1  # the raw count stays


@pytest.mark.parametrize(
    "windows,candidate,active",
    [
        ([window(True, True)], 100, 10),  # no inactive window answered
        ([window(False, True)], 100, 10),  # no active window answered
        (GOOD, 0, 0),  # nothing measured
        (GOOD, 100, 0),  # no held-out window active: π = 0
    ],
)
def test_row_has_no_f1_without_both_labels_or_a_prevalence(windows, candidate, active):
    assert row(record(), scores(windows, candidate, active), ReviewPolicy()) is None


def test_depth_splits_each_model_by_its_own_deepest_layer():
    rows = [{"model": "a", "layer": n} for n in range(6)] + [{"model": "b", "layer": 2}]
    got = depth(rows)
    assert [got[f"a/{n}"] for n in range(6)] == ["early"] * 2 + ["middle"] * 2 + ["late"] * 2
    assert got["b/2"] == "late"


def test_quartiles_need_two_values():
    assert quartiles([0.5]) is None
    assert quartiles([0.0, 1.0]) == [0.25, 0.5, 0.75]


def base(**kw):
    """An analysis row with defaults."""
    r = {"slug": "s", "time": "1", "status": "VERIFIED", "model": "m", "layer": 0,
         "pi_window": 0.5, "precision": 0.5, "f1": 0.6, "f1_lo": 0.5, "f1_hi": 0.7,
         "f1_always": 0.67, "balanced_accuracy": 0.6, "f1_token": 0.1}  # fmt: skip
    return {**r, **kw}


def test_summary_counts_scores_above_the_floor():
    s = summary([base(), base(f1=0.8, f1_lo=0.7), base(f1_token=None)])
    assert s["n"] == 3
    assert s["beats_always"] == round(1 / 3, 4)
    assert s["beats_always_ci"] == round(1 / 3, 4)
    assert s["f1_token"] == [0.1, 0.1, 0.1]
    assert summary([])["beats_always"] is None


def test_analyse_keeps_the_newest_score_per_unit_and_splits_by_group():
    rows = [
        base(time="1", f1=0.1),
        base(time="2", f1=0.9),
        base(slug="t", status="REJECTED", model="n", layer=3),
    ]
    out = analyse(rows, skipped=4)
    assert out["skipped"] == 4
    assert out["all"]["n"] == 3 and out["newest_per_unit"]["n"] == 2
    assert out["newest_per_unit"]["f1"][1] == pytest.approx(0.75)  # 0.9 and 0.6
    assert set(out["by_status"]) == {"VERIFIED", "REJECTED"}
    assert set(out["by_model"]) == {"m", "n"}
    assert set(out["verified_by_model"]) == {"m"}
    assert out["by_depth"]["early"]["n"] == 2 and out["by_depth"]["late"]["n"] == 1


def test_load_reads_scored_records_and_counts_those_with_no_f1(tmp_path, record):
    from prevalence_f1 import load

    from openinterpretability.core.analysis.explanation import ExplanationScores
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.harness.scoring.explanation_scores import judge_score

    def scored(active: int):
        s = ExplanationScores(
            slug=record.submission.identifier.slug, explanation="x", threshold=0.6,
            window_tokens=32, quantiles=1, quantile_edges=[], seed=3, corpus="c",
            candidate_windows=100, active_windows=active, detection_windows=GOOD,
            detection=judge_score(GOOD, 1),
        )  # fmt: skip
        verdict = record.verdict.model_copy(update={"explanation_scores": s})
        return record.model_copy(update={"verdict": verdict})

    unscored = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": None})}
    )
    root = experiments_dir(tmp_path) / "unit"
    root.mkdir(parents=True)
    for name, r in (("a", scored(10)), ("b", scored(0)), ("c", unscored)):
        (root / f"{name}.json").write_text(r.model_dump_json())
    rows, skipped = load(tmp_path, tmp_path / "no-backfill.jsonl")
    assert skipped == 1  # b: no held-out window active
    assert len(rows) == 1 and rows[0]["pi_window"] == 0.1 and rows[0]["tp"] == 3
