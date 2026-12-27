"""The Qwen2.5-0.5B arms in the numbers of the native-vs-learned paper (issue #12943)."""

import importlib.util
import json
from pathlib import Path

import pytest

from openinterpretability.core.records import evidence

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


def _unit(arm, share, verified=True):
    return {"kind": "unit", "arm": arm, "share": share, "verified": verified}


def test_coverage_ratio_counts_only_the_units_that_passed():
    rows = [_unit("latent", 0.1), _unit("latent", 0.1), _unit("latent", 0.0, verified=False),
            _unit("positive_pole", 0.3), _unit("positive_pole", 0.3),
            _unit("positive_pole", 0.9, verified=False)]  # fmt: skip
    out = nvl.coverage_ratio(rows, "Qwen2.5-0.5B", resamples=400)
    assert (out["kind"], out["model"], out["ratio"]) == ("coverage_ratio", "Qwen2.5-0.5B", 3.0)
    low, high = out["ci95"]
    assert low < 3.0 < high
    assert (out["latents_under_1e-6"], out["poles_under_1e-6"]) == (1, 0)
    assert out == nvl.coverage_ratio(rows, "Qwen2.5-0.5B", resamples=400)


def test_coverage_ratio_is_infinite_when_a_resample_has_no_latent_that_writes():
    rows = [_unit("latent", 0.1), _unit("latent", 0.0), _unit("positive_pole", 0.2)]
    assert nvl.coverage_ratio(rows, "m", resamples=400)["ci95"][1] == float("inf")


def test_sharpness_reads_the_units_that_passed_and_counts_each_failed_gate(tmp_path):
    rows = []
    for arm in nvl.ARMS:
        for name, verdict, accuracy, gate in (
            ("a", "VERIFIED", 0.9, True),
            ("b", "VERIFIED", 0.8, True),
            ("c", "REJECTED", 0.2, False),
        ):
            path = tmp_path / f"{arm}-{name}.json"
            metrics = {"balanced_accuracy": accuracy, "gates": {"specificity": gate}}
            path.write_text(json.dumps({"verdict": {"metrics": metrics}}))
            rows.append(_draw(arm, verdict, record=str(path)))
    rows.append(_draw("latent"))
    latent, pole = nvl.sharpness(rows, "Qwen2.5-0.5B")
    assert (latent["arm"], latent["verified"]) == ("latent", 2)
    assert latent["mean_balanced_accuracy_verified"] == 0.85
    assert latent["failed_gates"] == {"specificity": 1}
    assert pole["arm"] == "positive_pole"


def test_layer_budget_uses_the_models_own_widths():
    rows = [_draw("latent", "VERIFIED"), _draw("latent"), _draw("positive_pole", "VERIFIED"),
            _draw("positive_pole", "REJECTED")]  # fmt: skip
    out = nvl.layer_budget(nvl.transcoder_shares(rows), 100, 10, "qwen_layer")
    assert (out["kind"], out["latents"], out["neurons"]) == ("qwen_layer", 100, 10)
    assert (out["latent_audits"], out["latent_verified"]) == (50, 50)
    assert (out["pole_audits"], out["pole_verified"]) == (10, 5)


def test_unseen_text_follows_the_scan_corpus_and_never_repeats_it(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    unseen = importlib.import_module("native_vs_learned_unseen_text")
    assert unseen.corpus_texts(["a", "b"], ["cde"], 2) == ["a", "b", "cd"]
    with pytest.raises(ValueError, match="scan corpus"):
        unseen.corpus_texts(["ab"], ["abc"], 2)


def test_prompt_sizes_give_the_tokens_only_where_a_record_keeps_them(tmp_path):
    def draw(arm, name, **spent):
        call = {"agent": "proposer", "prompt_chars": 10, **spent}
        path = tmp_path / f"{name}.json"
        costs = {"llm_calls": [call, {**call, "agent": "reviewer"}]}
        path.write_text(json.dumps({"submission": {"provenance": {"costs": costs}}}))
        return _draw(arm, "VERIFIED", record=str(path))

    rows = [draw("latent", "a", prompt_tokens=100, cost_usd=1.0),
            draw("latent", "b", prompt_tokens=300, cost_usd=2.0),
            draw("positive_pole", "c", prompt_tokens=None, cost_usd=None)]  # fmt: skip
    latent, _, pole, _ = nvl.prompt_sizes(rows, "qwen_prompt")
    assert (latent["kind"], latent["median_chars"]) == ("qwen_prompt", 10)
    assert (latent["median_prompt_tokens"], latent["median_cost_usd"]) == (200, 1.5)
    assert "median_prompt_tokens" not in pole
