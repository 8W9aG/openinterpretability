"""``scripts/joint_ablation_contrast.py``: the four-point contrast of a joint ablation (#9978)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

from openinterpretability.harness.readouts.covariance import joint_ablation

_DIR = Path(__file__).parents[1] / "scripts"
_SPEC = importlib.util.spec_from_file_location(
    "joint_ablation_contrast", _DIR / "joint_ablation_contrast.py"
)
jc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = jc
_SPEC.loader.exec_module(jc)

PROMPTS = ["abcde", "hello world", "zzzz"]


def _record(prompts, ja=None, layer=1, idx=2, pole="positive"):
    counterfactuals = [{"base_prompt": prompts[0]}]
    tests = [
        {"kind": "positive_holdout", "prompt": p, "expected_active": True} for p in prompts[1:]
    ]
    tests += [
        {"kind": "hard_negative", "prompt": "never", "expected_active": False},
        {"kind": "counterfactual", "prompt": "never", "expected_active": None},
    ]
    return {
        "submission": {
            "identifier": {"layer": layer, "neuron_idx": idx, "pole": pole},
            "counterfactuals": counterfactuals,
        },
        "verdict": {"adversarial_test_results": tests, "joint_ablation": ja},
    }


def test_joint_prompts_take_base_prompts_and_expected_active_probes():
    assert jc.joint_prompts(_record(PROMPTS)) == PROMPTS


def test_centre_removes_the_mean_over_the_vocabulary():
    y = jc.centre(torch.tensor([[1.0, 2.0, 3.0]]) + 7)
    assert torch.allclose(y, torch.tensor([[-1.0, 0.0, 1.0]]))


def test_contrast_is_zero_when_effects_add_and_not_otherwise():
    clean, a, b = torch.randn(3, 2, 5)
    y = {"clean": clean, "single": clean + a, "partners": clean + b, "joint": clean + a + b}
    assert torch.allclose(jc.contrast(y), torch.zeros(2, 5), atol=1e-6)
    y["joint"] = clean + a + b + 1.5 * a
    assert torch.allclose(jc.contrast(y), 1.5 * a, atol=1e-6)


def test_fisher_ignores_a_constant_shift():
    p = torch.softmax(torch.randn(2, 6), -1)
    a = torch.randn(2, 6)
    assert torch.allclose(jc.fisher(p, a + 3.0, a), jc.fisher(p, a, a), atol=1e-6)
    assert torch.allclose(jc.fisher(p, torch.ones(2, 6), a), torch.zeros(2), atol=1e-6)


def _corners(clean, a, b, extra=0.0):
    raw = {
        "clean": clean,
        "single": clean + a,
        "partners": clean + b,
        "joint": clean + a + b + extra,
    }
    return {name: torch.log_softmax(v, -1) for name, v in raw.items()}


def test_sums_of_aligned_additive_changes_give_a_ratio_above_one_and_no_interaction():
    torch.manual_seed(0)
    clean, a = torch.randn(4, 50), 0.01 * torch.randn(4, 50)
    sums = jc.Sums()
    logp = _corners(clean, a, a)
    sums.add(logp, jc.contrast({k: jc.centre(v) for k, v in logp.items()}))
    row = sums.row()
    assert row["interaction"] < 1e-3
    assert row["floor"] == pytest.approx(0.0, abs=1e-9)
    assert row["cosine"] == pytest.approx(1.0, abs=1e-5)
    assert row["additive_ratio"] == pytest.approx(3.0, abs=1e-4)  # 1 + 2·aᵀFa / aᵀFa
    ratio = (row["kl_joint"] - row["kl_partners"]) / row["kl_single"]
    assert ratio == pytest.approx(3.0, rel=0.05)  # the KL ratio reads overlap, not masking
    assert row["tokens"] == 4


def test_sums_measure_an_interaction_and_the_other_composition():
    torch.manual_seed(1)
    clean, a, b = torch.randn(3, 4, 30)
    sums = jc.Sums()
    logp = _corners(clean, a, b, extra=-a)  # the partners' removal cancels the pole's effect
    sums.add(logp, torch.zeros(4, 30))
    row = sums.row()
    assert row["interaction"] == pytest.approx(1.0, rel=1e-4)
    assert row["floor"] == pytest.approx(1.0, rel=1e-4)  # T against an all-zero T₁


def test_measure_on_the_toy_model_matches_the_stored_kls(toy_runner):
    ja = joint_ablation(toy_runner, PROMPTS, 1, 2, "positive", partners=[0, 5])
    record = _record(PROMPTS, ja.model_dump())
    row = jc.measure(toy_runner, record)
    for name in ("single", "partners", "joint"):
        assert row[f"kl_{name}"] == pytest.approx(row[f"stored_kl_{name}"], rel=1e-3, abs=1e-8)
    assert row["stored_ratio"] == ja.redundancy_ratio
    assert row["prompts"] == 3 and row["partners"] == [0, 5]
    assert row["floor"] < 1e-3
    assert math.isfinite(row["interaction"]) and math.isfinite(row["additive_ratio"])
    # The review records the same contrast from its own corners, with no extra pass (#12330).
    assert ja.interaction == pytest.approx(row["interaction"], rel=1e-3, abs=1e-6)
    assert ja.additive_ratio == pytest.approx(row["additive_ratio"], rel=1e-3, abs=1e-6)


def _write(wiki: Path, model: str, name: str, ratio) -> None:
    path = wiki / "experiments" / model / "L0" / f"{name}-positive" / "20260101T000000Z.json"
    path.parent.mkdir(parents=True)
    ja = None if ratio is None else {"redundancy_ratio": ratio}
    path.write_text(json.dumps({"verdict": {"joint_ablation": ja}}))


def test_sample_draws_each_stratum_and_skips_records_without_a_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "MODELS", ("m",))
    monkeypatch.setattr(jc, "PER_STRATUM", 1)
    for name, ratio in [("N1", 2.0), ("N2", 3.0), ("N3", 0.2), ("N4", 1.05), ("N5", 1.3)]:
        _write(tmp_path, "m", name, ratio)
    _write(tmp_path, "m", "N6", None)
    rows = jc.draw(tmp_path)
    assert [r["stratum"] for r in rows] == ["high", "low", "near_one"]
    assert {r["ratio"] for r in rows[1:]} == {0.2, 1.05}
    assert rows[0]["ratio"] in (2.0, 3.0)
    assert jc.draw(tmp_path) == rows  # the seed fixes the draw


def _row(model, stratum, ratio, interaction, floor=0.001, additive=None):
    return {
        "model": model,
        "stratum": stratum,
        "stored_ratio": ratio,
        "interaction": interaction,
        "floor": floor,
        "cosine": 0.5,
        "additive_ratio": ratio if additive is None else additive,
    }


def test_summarise_counts_far_ratios_with_t_near_zero():
    rows = [
        _row("a", "high", 2.0, 0.01),
        _row("a", "low", 0.2, 0.5, additive=0.6),
        _row("b", "near_one", 1.0, 0.002, floor=0.001),
    ]
    out = jc.summarise(rows)
    assert set(out) == {"a", "b", "all"}
    assert out["a"]["far_from_one"] == 2 and out["a"]["far_with_t_near_zero"] == 1
    assert out["all"]["resolved"] == 2  # 0.002 is within 3 floors of 0.001
    assert out["all"]["additive_within_0_1"] == 2
    assert out["a"]["median_additive_error"] == 0.2
    assert set(out["b"]["by_stratum"]) == {"near_one"}
    assert jc._median([]) is None


def test_commands_sample_run_resume_and_report(tmp_path, monkeypatch, toy_runner):
    from click.testing import CliRunner

    ja = joint_ablation(toy_runner, PROMPTS, 1, 2, "positive", partners=[0, 5])
    record = _record(PROMPTS, ja.model_dump())
    record["submission"]["identifier"]["model_name"] = "toy"
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    for name in ("SAMPLE", "ROWS", "REPORT"):
        monkeypatch.setattr(jc, name, tmp_path / f"{name}.json")
    item = {"record": str(path), "model": "toy", "stratum": "near_one", "ratio": 1.0}
    monkeypatch.setattr(jc, "draw", lambda: [item])
    loads = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner", lambda *a: loads.append(a) or toy_runner
    )
    cli = CliRunner()
    assert cli.invoke(jc.cli, ["sample"]).exit_code == 0
    assert jc._read(jc.SAMPLE) == [item]
    for _ in range(2):  # the second run finds the row and measures nothing
        result = cli.invoke(jc.cli, ["run"])
        assert result.exit_code == 0, result.output
    assert loads == [("toy", "cpu", "float32", None, None)]
    rows = jc._read(jc.ROWS)
    assert len(rows) == 1 and rows[0]["stratum"] == "near_one"
    assert cli.invoke(jc.cli, ["report"]).exit_code == 0
    assert json.loads(jc.REPORT.read_text())["all"]["records"] == 1
    assert jc._read(tmp_path / "missing.jsonl") == []
