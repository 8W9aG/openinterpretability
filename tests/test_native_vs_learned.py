"""The Qwen2.5-0.5B arms in the numbers of the native-vs-learned paper (issue #12943)."""

import importlib.util
import json
from pathlib import Path

import pytest

from openinterpretability.core import evidence

SCRIPT = Path(__file__).parents[1] / "scripts" / "native_vs_learned.py"
spec = importlib.util.spec_from_file_location("native_vs_learned", SCRIPT)
nvl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nvl)


def _draw(arm, verdict=None, **extra):
    outcome = "live" if verdict else "dead"
    return {"arm": arm, "outcome": outcome, "verdict": verdict, **extra}


def test_qwen_shares_name_the_model_and_test_the_arms_against_each_other():
    rows = [
        _draw("latent", "VERIFIED"),
        _draw("latent", "NEEDS_REVISION"),
        _draw("latent"),
        _draw("positive_pole", "VERIFIED"),
        _draw("positive_pole", "VERIFIED"),
    ]
    live, counted, poles, test = nvl.qwen_shares(rows)
    assert {r["model"] for r in (live, counted, poles)} == {"Qwen2.5-0.5B"}
    # Their own kind: Figure 1 draws every "share" row, and these had another review.
    assert {r["kind"] for r in (live, counted, poles)} == {"qwen_share"}
    assert [(r["verified"], r["units"]) for r in (live, counted, poles)] == [(1, 2), (1, 3), (2, 2)]
    assert test["kind"] == "qwen_test"
    assert test["fisher_p_live"] == nvl.fisher_exact(1, 2, 2, 2)
    assert test["fisher_p_dead_counted"] == nvl.fisher_exact(1, 3, 2, 2)


def test_gpt2_shares_keep_their_model_and_kind():
    rows = [_draw("latent", "VERIFIED"), _draw("positive_pole", "VERIFIED")]
    out = nvl.transcoder_shares(rows)
    assert {(r["kind"], r["model"]) for r in out} == {("share", "GPT-2 small")}


def _score(active, detection, fuzzing):
    def part(value):
        return {"balanced_accuracy": value or 1.0, "true_positive_rate": value}

    return {
        "active_windows": active,
        "detection": part(detection),
        "fuzzing": fuzzing and part(fuzzing),
    }


@pytest.fixture
def scored(tmp_path):
    """Write one record per score, and return its draw-log row."""

    def write(arm, name, scores):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"verdict": {"explanation_scores": scores}}))
        return _draw(arm, "VERIFIED", unit=name, record=str(path))

    return write


def test_a_unit_that_never_fires_does_not_raise_the_median_score(scored):
    rows = [
        scored("latent", "a", _score(0, None, None)),
        scored("latent", "b", _score(38, 0.5, 0.5)),
        scored("latent", "c", _score(24, 0.7, 0.6)),
        scored("positive_pole", "d", _score(502, 0.54, 0.58)),
        _draw("latent"),
    ]
    latent, pole = nvl.explanation_scores(nvl.unit_scores(rows, "Qwen2.5-0.5B"))
    assert (latent["arm"], latent["units"], latent["silent_units"]) == ("latent", 3, 1)
    assert latent["median_active_windows"] == 24
    assert (latent["detection_units"], latent["detection_median"]) == (2, 0.6)
    assert (latent["fuzzing_units"], latent["fuzzing_median"]) == (2, 0.55)
    assert (latent["detection_at_chance"], latent["fuzzing_at_chance"]) == (1, 1)
    assert (pole["arm"], pole["units"], pole["detection_median"]) == ("positive_pole", 1, 0.54)
    assert pole["model"] == "Qwen2.5-0.5B" and pole["detection_at_chance"] == 0


def test_a_unit_that_never_fires_gets_no_score_and_a_dead_draw_gets_no_row(scored):
    rows = [scored("latent", "a", _score(0, None, None)), _draw("latent"),
            scored("positive_pole", "b", _score(9, 0.7, None))]  # fmt: skip
    silent, fired = nvl.unit_scores(rows, "Qwen2.5-0.5B")
    assert (silent["unit"], silent["active_windows"]) == ("a", 0)
    assert silent["detection"] is None and silent["fuzzing"] is None
    assert (fired["unit"], fired["verdict"], fired["model"]) == ("b", "VERIFIED", "Qwen2.5-0.5B")
    assert (fired["kind"], fired["detection"], fired["fuzzing"]) == ("unit_score", 0.7, None)


def test_scores_that_a_record_keeps_as_a_reference_are_loaded(scored, tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setattr(evidence, "store_dir", lambda: store)
    rows = []
    for arm in nvl.ARMS:
        row = scored(arm, arm, _score(38, 0.6, 0.7))
        path = Path(row["record"])
        slim = evidence.split(json.loads(path.read_text()), store)
        assert evidence.is_ref(slim["verdict"]["explanation_scores"])
        path.write_text(json.dumps(slim))
        rows.append(row)
    latent, _ = nvl.explanation_scores(nvl.unit_scores(rows, "Qwen2.5-0.5B"))
    assert (latent["median_active_windows"], latent["fuzzing_median"]) == (38, 0.7)


def test_an_arm_where_no_unit_fires_has_no_median(scored):
    rows = [
        scored("latent", "a", _score(0, None, None)),
        scored("positive_pole", "b", _score(0, None, None)),
    ]
    latent, _ = nvl.explanation_scores(nvl.unit_scores(rows, "Qwen2.5-0.5B"))
    assert latent["detection_units"] == 0 and latent["detection_median"] is None


def test_coverage_takes_the_mean_over_the_models_own_layers():
    rows = []
    for arm in nvl.ARMS:
        rows += [
            {"kind": "layer", "arm": arm, "share_verified": 0.24, "fve_verified": 0.12,
             "share_audited": 0.48, "basis_share": 1.0, "width": 10},
            {"kind": "unit", "arm": arm, "verified": True, "share": 0.24},
        ]  # fmt: skip
    latent, pole = nvl.coverage(rows, 24, "Qwen2.5-0.5B", "qwen_coverage")
    assert latent["kind"] == pole["kind"] == "qwen_coverage"
    assert latent["model"] == "Qwen2.5-0.5B"
    assert latent["model_share_verified"] == 0.01 and latent["model_fve_verified"] == 0.005
    assert nvl.coverage(rows)[0]["model_share_verified"] == 0.02
    assert nvl.coverage(rows)[0]["kind"] == "coverage"
