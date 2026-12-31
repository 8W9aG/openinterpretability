from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
import torch
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import joint_test_judge as jtj
import joint_test_measure as jtm
import joint_test_sample as jts
import joint_test_schema as jtschema
import joint_test_scoring as jtscore
import joint_test_table as jtt

from openinterpretability.harness.sister_math import Match


def test_committed_joint_test_table_and_schema_valid() -> None:
    repo = Path(__file__).resolve().parents[1]
    jsonl_path = repo / "docs/analyses/joint-test-table.jsonl"
    json_path = repo / "docs/analyses/joint-test-table.json"
    schema_path = repo / "schema/joint-test-table-0.1.json"

    rows = [
        jtschema.JointTestRow.model_validate_json(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 200
    assert sum(r.arm == "trained" for r in rows) == 160
    assert sum(r.arm == "untrained" for r in rows) == 40
    assert len({r.unit_id for r in rows}) == 200

    saved_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert saved_schema == jtschema.schema_dict()

    saved_summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_summary["units"] == 200
    for key in (
        "probe_verdict",
        "simulation_window_ba",
        "own_detection_ba",
        "steering_concept_rate",
        "sister_search",
        "transfer_detection_ba",
    ):
        assert saved_summary["coverage"][key]["fraction"] >= jtschema.MIN_COVERAGE


def test_schema_write_and_summarise_handles_empty_arm(tmp_path: Path) -> None:
    out = jtschema.write_schema(tmp_path / "s.json")
    assert json.loads(out.read_text(encoding="utf-8")) == jtschema.schema_dict()

    row = jtschema.JointTestRow(
        unit_id="j000",
        arm="trained",
        source="gpt2-registry",
        model="openai-community/gpt2",
        layer=0,
        layer_half="early",
        neuron=1,
        pole="positive",
        explanation="Fires on cats.",
        max_activation=2.0,
        first_token_floor=False,
        probe=jtschema.ProbeResult(verdict="VERIFIED", standing="VERIFIED", verified=True),
    )
    summary = jtschema.summarise_table([row])
    assert summary["units"] == 1
    assert summary["auroc_trained_over_untrained"]["probe_verified"] is None
    assert summary["strata"]["untrained"]["probe_ba"] == {"n": 0}
    assert jtschema.test_coverage([])["probe_verdict"]["fraction"] == 0.0


def test_sample_helpers_and_manifest_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert jts.model_key("m", None) == "m"
    assert jts.model_key("m", 2) == "m#init=2"
    assert jts._set_aside_paths(tmp_path) == set()

    (tmp_path / "errata.jsonl").write_text(
        json.dumps({"set_aside": True, "records": ["a/b.json"]})
        + "\n"
        + json.dumps({"set_aside": False, "records": ["c/d.json"]})
        + "\n",
        encoding="utf-8",
    )
    assert jts._set_aside_paths(tmp_path) == {"a/b.json"}

    wiki_gpt2 = tmp_path / "wiki/experiments/openai-community--gpt2"
    rec_dir = wiki_gpt2 / "L0/N5-positive"
    rec_dir.mkdir(parents=True)
    record = {
        "submission": {
            "identifier": {
                "kind": "mlp_neuron_pole",
                "model_name": "openai-community/gpt2",
                "layer": 0,
                "neuron_idx": 5,
                "pole": "positive",
            },
            "natural_language_explanation": "Fires on test.",
            "max_activation": 3.0,
            "first_token_floor": True,
            "top_examples": [{"text": "hello"}],
        },
        "verdict": {
            "status": "VERIFIED",
            "timestamp": "2026-12-01T00:00:00Z",
            "metrics": {"balanced_accuracy": 0.9, "specificity": 0.95, "sensitivity": 0.85},
        },
    }
    (rec_dir / "20261201T000000Z.json").write_text(json.dumps(record), encoding="utf-8")
    # Sister study and negative pole are ignored.
    bad_dir = wiki_gpt2 / "L0/N6-negative"
    bad_dir.mkdir(parents=True)
    bad = json.loads(json.dumps(record))
    bad["submission"]["identifier"]["pole"] = "negative"
    (bad_dir / "20261201T000000Z.json").write_text(json.dumps(bad), encoding="utf-8")
    sis_dir = wiki_gpt2 / "L7/N8-positive"
    sis_dir.mkdir(parents=True)
    sis = json.loads(json.dumps(record))
    sis["submission"]["identifier"]["layer"] = 7
    sis["submission"]["sister_of"] = "other/L0/N1-positive/1"
    (sis_dir / "20261201T000000Z.json").write_text(json.dumps(sis), encoding="utf-8")

    buckets = jts._scan_registry_candidates(wiki_gpt2, set(), set())
    assert len(buckets["early"]) == 1 and len(buckets["late"]) == 0

    monkeypatch.setattr(jts, "_load_untrained_null_units", lambda: ([], set()))
    with pytest.raises(ValueError, match="need 2 early"):
        jts.build_manifest(tmp_path / "m.json", per_half=2, wiki_gpt2=wiki_gpt2, wiki_dir=tmp_path)


def test_format_job_results_and_run_sisters_cached(tmp_path: Path) -> None:
    job = SimpleNamespace(
        other=("openai-community/gpt2#init=2", None),
        found={
            (1, 2, "positive"): SimpleNamespace(
                matches=[Match(3, 4, "negative", 0.5)],
                back=[Match(1, 2, "positive", 0.5)],
                rotated=0.2,
            )
        },
    )
    res = jts._format_job_results(
        job, [{"unit_id": "j000", "layer": 1, "neuron": 2, "pole": "positive"}]
    )
    assert res["j000"]["sister_init_seed"] == 2
    assert res["j000"]["is_sister"] is True

    sis_path = tmp_path / "sisters.json"
    sis_path.write_text(json.dumps(res), encoding="utf-8")
    loaded = jts.run_sisters([{"unit_id": "j000"}], sis_path)
    assert loaded == res


def test_measure_window_helpers() -> None:
    peak, floor, top = jtm.infer_peak_and_floor([[0.1, 4.0], [0.1, 0.2]], [0, 1], 4.0, False)
    assert (peak, floor, top) == (4.0, False, set())

    peak2, floor2, top2 = jtm.infer_peak_and_floor(
        [[5.0, 0.1], [5.0, 2.0], [5.0, 0.0]], [0, 1, 2], None, None
    )
    assert floor2 is True and peak2 == 2.0 and 1 in top2

    peak3, floor3, _ = jtm.infer_peak_and_floor([[0.0, 0.0]], [0], None, None)
    assert (peak3, floor3) == (0.0, False)

    # Active and inactive sampling path plus zero-active fallback.
    windows = [f"w{i}" for i in range(40)]
    toks = [["a", "b", "c", "d"] for _ in range(40)]
    acts = [
        [0.0, 0.0, float(i + 1) * 0.2, 0.0] if i < 20 else [0.0, 0.0, 0.0, 0.0] for i in range(40)
    ]
    docs = list(range(40))
    bundle = jtm.build_window_samples(
        windows,
        toks,
        acts,
        docs,
        excluded_docs={0},
        peak=4.0,
        skip_first=True,
        seed=0,
        include_sim=True,
    )
    assert bundle["active_windows"] > 0 and len(bundle["detection"]) > 0
    assert len(bundle["fuzzing"]) > 0 and len(bundle["simulation"]) > 0

    zero_bundle = jtm.build_window_samples(
        windows[:5],
        toks[:5],
        [[0.0, 0.0, 0.0, 0.0]] * 5,
        docs[:5],
        excluded_docs=set(),
        peak=4.0,
        skip_first=True,
        seed=0,
        include_sim=True,
    )
    assert zero_bundle["active_windows"] == 0 and zero_bundle["fuzzing"] == []

    assert jtm._excluded_doc_ids(["alpha", "beta"], ["alp"], {1}, True) == {0}
    assert jtm._excluded_doc_ids(["alpha", "beta"], [], {1}, True) == {1}
    assert jtm._excluded_doc_ids(["alpha", "beta"], [], {1}, False) == set()


def test_judge_validators_and_run_judges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from openinterpretability.agents.judge import DetectionAnswer
    from openinterpretability.sessions.ask_direct import DirectError

    idx_chk = jtj._checked_index_answer(DetectionAnswer, "active", 3)
    assert idx_chk('{"active": [1, 3]}').active == [1, 3]
    with pytest.raises(ValueError, match="out of range"):
        idx_chk('{"active": [4]}')

    sim_chk = jtj._checked_sim_answer([{"tokens": ["a", "b"]}])
    assert (
        sim_chk('{"activations": [{"text": 0, "token": 1, "value": 5}]}').activations[0].value == 5
    )
    with pytest.raises(ValueError, match="text 1 out of range"):
        sim_chk('{"activations": [{"text": 1, "token": 0, "value": 5}]}')
    with pytest.raises(ValueError, match="token 2 out of range"):
        sim_chk('{"activations": [{"text": 0, "token": 2, "value": 5}]}')

    udir = tmp_path / "j000"
    udir.mkdir()
    win = {
        "text": "a b",
        "tokens": ["a", " b"],
        "activations": [0.0, 2.0],
        "start": 1,
        "highlighted": [1],
    }
    bundle = {
        "threshold": 0.5,
        "quantile_edges": [],
        "candidate_windows": 2,
        "active_windows": 1,
        "max_activation": 2.0,
        "first_token_floor": True,
        "detection": [win],
        "fuzzing": [win],
        "simulation": [win],
    }
    (udir / "own.windows.json").write_text(json.dumps(bundle), encoding="utf-8")
    (udir / "sister.windows.json").write_text(json.dumps(bundle), encoding="utf-8")
    task = {
        "slug": "m/L0/N0-positive",
        "output_effect": "Fires on b.",
        "seed": 0,
        "multiples": [1.0],
        "prompts": ["The"],
        "texts": [
            {"prompt": "The", "continuation": " a", "conditions": ["baseline", "ablated"]},
            {
                "prompt": "The",
                "continuation": " b",
                "conditions": ["clamped:0", "control:0", "prompted"],
            },
        ],
    }
    (udir / "steering.task.json").write_text(json.dumps(task), encoding="utf-8")
    (udir / "steering.meta.json").write_text(
        json.dumps(
            {
                "unit_kl": [0.1],
                "control_kl": [0.02],
                "fluency_baseline": -2.0,
                "fluency_clamped": [-2.5],
                "fluency_control": [-2.1],
            }
        ),
        encoding="utf-8",
    )

    fake_provider = SimpleNamespace(name="deepseek", model="deepseek-flash", max_tokens=256)
    monkeypatch.setattr("openinterpretability.sessions.providers.load", lambda _n: fake_provider)

    def fake_send(_p, body):
        content = body["messages"][0]["content"]
        if '"activations"' in content:
            txt = '{"activations": [{"text": 0, "token": 1, "value": 8}]}'
        elif '"active"' in content:
            txt = '{"active": [1]}'
        elif '"correct"' in content:
            txt = '{"correct": [1]}'
        else:
            txt = '{"shown": [2]}'
        return {"content": [{"type": "text", "text": txt}], "usage": {}}

    manifest = [{"unit_id": "j000", "pole": "positive", "explanation": "Fires on b."}]
    done, failed = jtj.run_judges(manifest, tmp_path, workers=2, send=fake_send)
    assert (done, failed) == (6, 0)
    assert jtj.run_judges(manifest, tmp_path, workers=2, send=fake_send) == (0, 0)

    # Failure branch increments failed counter without crashing.
    (udir / "sim.json").unlink()

    def failing_send(_p, _b):
        raise DirectError("boom")

    done2, failed2 = jtj.run_judges(manifest, tmp_path, workers=1, send=failing_send)
    assert (done2, failed2) == (0, 1)


def test_scoring_correlations_and_collect_table(tmp_path: Path) -> None:
    assert jtscore._pearson([1.0], [1.0]) is None
    assert jtscore._pearson([1.0, 1.0], [1.0, 2.0]) is None
    assert jtscore._pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert jtscore._spearman([1.0], [1.0]) is None
    assert jtscore._spearman([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]) > 0.9

    udir = tmp_path / "j000"
    udir.mkdir()
    act_win = {
        "text": "cat",
        "tokens": ["a", " cat"],
        "activations": [0.0, 2.0],
        "start": 1,
        "highlighted": [1],
    }
    inact_win = {
        "text": "dog",
        "tokens": ["a", " dog"],
        "activations": [0.0, 0.0],
        "start": 1,
        "highlighted": [1],
    }
    bundle = {
        "threshold": 0.5,
        "quantile_edges": [],
        "candidate_windows": 2,
        "active_windows": 1,
        "max_activation": 2.0,
        "first_token_floor": True,
        "detection": [act_win, inact_win],
        "fuzzing": [act_win, inact_win],
        "simulation": [act_win, inact_win],
    }
    (udir / "own.windows.json").write_text(json.dumps(bundle), encoding="utf-8")
    (udir / "sister.windows.json").write_text(json.dumps(bundle), encoding="utf-8")
    (udir / "sim.json").write_text(
        json.dumps({"activations": [{"text": 0, "token": 1, "value": 9}]}), encoding="utf-8"
    )
    (udir / "own.detection.json").write_text(json.dumps({"active": [1]}), encoding="utf-8")
    (udir / "own.fuzzing.json").write_text(json.dumps({"correct": [1]}), encoding="utf-8")
    (udir / "transfer.detection.json").write_text(json.dumps({"active": [1]}), encoding="utf-8")
    (udir / "transfer.fuzzing.json").write_text(json.dumps({"correct": [1]}), encoding="utf-8")
    task = {
        "slug": "m/L0/N0-positive",
        "output_effect": "Fires on cat.",
        "seed": 0,
        "multiples": [1.0],
        "prompts": ["The"],
        "texts": [
            {
                "prompt": "The",
                "continuation": " x",
                "conditions": ["baseline", "ablated", "control:0"],
            },
            {"prompt": "The", "continuation": " cat", "conditions": ["clamped:0", "prompted"]},
        ],
    }
    (udir / "steering.task.json").write_text(json.dumps(task), encoding="utf-8")
    (udir / "steering.meta.json").write_text(
        json.dumps(
            {
                "unit_kl": [0.2],
                "control_kl": [0.01],
                "fluency_baseline": -1.5,
                "fluency_clamped": [-1.8],
                "fluency_control": [-1.6],
            }
        ),
        encoding="utf-8",
    )
    (udir / "steering.json").write_text(json.dumps({"shown": [2]}), encoding="utf-8")

    manifest = [
        {
            "unit_id": "j000",
            "arm": "trained",
            "source": "gpt2-registry",
            "model": "openai-community/gpt2",
            "init_seed": None,
            "layer": 0,
            "layer_half": "early",
            "neuron": 0,
            "pole": "positive",
            "record_path": "wiki/a.json",
            "explanation": "Fires on cat.",
            "probe": {
                "verdict": "VERIFIED",
                "standing": "VERIFIED",
                "verified": True,
                "balanced_accuracy": 0.9,
                "specificity": 0.95,
                "sensitivity": 0.85,
            },
        }
    ]
    sisters = {
        "j000": {
            "sister_model": "Qwen/Qwen2.5-0.5B",
            "sister_init_seed": None,
            "sister_layer": 1,
            "sister_neuron": 2,
            "sister_pole": "positive",
            "pearson": 0.6,
            "back_pearson": 0.6,
            "rotated_ref": 0.2,
            "above_rotated": True,
            "is_mutual": True,
            "is_sister": True,
        }
    }

    def fake_embed(_m, texts):
        # "Fires on cat." aligns with "cat", orthogonal to "dog".
        rows = []
        for t in texts:
            rows.append([1.0, 0.0] if "cat" in t else [0.0, 1.0])
        return torch.tensor(rows)

    rows, summary = jtt.collect_table(
        manifest,
        sisters,
        tmp_path,
        out_stem=tmp_path / "out",
        schema_path=tmp_path / "schema.json",
        embed_fn=fake_embed,
    )
    assert len(rows) == 1
    assert rows[0].simulation.window_balanced_accuracy == 1.0
    assert rows[0].own_score.detection_ba == 1.0
    assert rows[0].own_score.embedding_auroc == 1.0
    assert rows[0].steering.lift_over_control == 1.0
    assert rows[0].sister_transfer.detection_ba == 1.0
    assert summary["coverage"]["probe_verdict"]["fraction"] == 1.0

    # Missing files return None and trigger coverage failure when enforced.
    assert jtscore.score_simulation({}, tmp_path / "missing.json") is None
    assert jtscore.score_steering_unit(tmp_path / "missing_dir") is None
    with pytest.raises(click.ClickException, match="coverage below"):
        jtt._check_coverage(
            {
                k: {"fraction": 0.5}
                for k in (
                    "probe_verdict",
                    "simulation_window_ba",
                    "own_detection_ba",
                    "steering_concept_rate",
                    "sister_search",
                    "transfer_detection_ba",
                )
            }
        )


def test_cli_schema_command(tmp_path: Path) -> None:
    out = tmp_path / "s.json"
    result = CliRunner().invoke(jtt.cli, ["schema", "--out", str(out)])
    assert result.exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8")) == jtschema.schema_dict()
