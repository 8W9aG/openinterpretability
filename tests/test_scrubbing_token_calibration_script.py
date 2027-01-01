"""Tests for token-level causal scrubbing calibration (#15505)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tok = _load("scrubbing_token_calibration")


def _trow(pole, verdict, win_sim, tok_sim, different=1.0, same=0.2, model="m", corr=0.5):
    return {
        "record": f"{pole}.json",
        "pole": pole,
        "model": model,
        "verdict": verdict,
        "targets": 4,
        "same_kl": same,
        "different_kl": different,
        "window_simulated_kl": win_sim,
        "token_simulated_kl": tok_sim,
        "site_corr": corr,
    }


def test_sample_rows_stratifies_by_model_and_verdict():
    rows = (
        [
            {
                "record": f"g/v{i}.json",
                "model": "openai-community/gpt2",
                "verdict": "VERIFIED",
                "targets": 5,
            }
            for i in range(4)
        ]
        + [
            {
                "record": f"g/r{i}.json",
                "model": "openai-community/gpt2",
                "verdict": "REJECTED",
                "targets": 5,
            }
            for i in range(4)
        ]
        + [
            {
                "record": "g/zero.json",
                "model": "openai-community/gpt2",
                "verdict": "VERIFIED",
                "targets": 0,
            },
            {
                "record": "other/v0.json",
                "model": "Qwen/Qwen2.5-1.5B",
                "verdict": "VERIFIED",
                "targets": 5,
            },
        ]
    )
    picked = tok.sample_rows(rows, models=("openai-community/gpt2",), per_cell=2, seed=7)
    assert len(picked) == 4
    assert sum(r["verdict"] == "VERIFIED" for r in picked) == 2
    assert sum(r["verdict"] == "REJECTED" for r in picked) == 2
    assert all(r["targets"] > 0 for r in picked)
    # Deterministic for the same seed.
    assert picked == tok.sample_rows(rows, models=("openai-community/gpt2",), per_cell=2, seed=7)


def test_predictions_grid_scales_values_and_ignores_out_of_range():
    resp = tok.SimulationResponse(
        activations=[
            tok.TokenActivation(text=0, token=1, value=5),
            tok.TokenActivation(text=1, token=0, value=10),
            tok.TokenActivation(text=9, token=0, value=4),  # out of range text
            tok.TokenActivation(text=0, token=9, value=4),  # out of range token
        ]
    )
    grid, nonzero = tok.predictions_grid(resp, [["a", "b"], ["c"]], max_activation=4.0)
    assert nonzero == 2
    assert grid == [[0.0, 2.0], [4.0]]


def test_pearson_handles_correlated_anticorrelated_and_degenerate_inputs():
    assert tok.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert tok.pearson([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    assert tok.pearson([1.0], [1.0]) is None
    assert tok.pearson([1.0, 2.0], [1.0]) is None
    assert tok.pearson([2.0, 2.0], [1.0, 3.0]) is None


def test_token_simulator_prompt_and_simulate(monkeypatch):
    from openinterpretability.core.exceptions import AgentError

    prompt = tok.TokenSimulator.build_prompt("Fires on cats.", "positive", [["the", " cat"]])
    assert "Fires on cats." in prompt and "[0]the[1] cat" in prompt
    sim = tok.TokenSimulator(model="deepseek/deepseek-flash")
    expected = tok.SimulationResponse(activations=[tok.TokenActivation(text=0, token=1, value=8)])
    monkeypatch.setattr(sim, "structured", lambda model, text: expected)
    assert sim.simulate("Fires on cats.", "positive", [["the", " cat"]]) == expected

    # On AgentError with many windows, simulate falls back to chunks and offsets text indices.
    windows = [["a", "b"] for _ in range(tok.CHUNK_WINDOWS + 2)]
    calls = []

    def flaky(model, text):
        calls.append(text)
        if len(calls) == 1:
            raise AgentError("max_tokens")
        return tok.SimulationResponse(activations=[tok.TokenActivation(text=0, token=1, value=6)])

    monkeypatch.setattr(sim, "structured", flaky)
    merged = sim.simulate("Broad.", "positive", windows)
    assert len(calls) == 3
    assert [(a.text, a.token, a.value) for a in merged.activations] == [
        (0, 1, 6),
        (tok.CHUNK_WINDOWS, 1, 6),
    ]

    # With <= CHUNK_WINDOWS, AgentError propagates.
    monkeypatch.setattr(
        sim, "structured", lambda model, text: (_ for _ in ()).throw(AgentError("x"))
    )
    with pytest.raises(AgentError):
        sim.simulate("Short.", "positive", [["a"]])


def test_token_summary_compares_window_and_token_ratios():
    rows = [
        _trow("a", "VERIFIED", win_sim=0.5, tok_sim=0.1, model="x", corr=0.8),
        _trow("b", "REJECTED", win_sim=0.5, tok_sim=0.9, model="x", corr=0.1),
        _trow("c", "VERIFIED", win_sim=0.4, tok_sim=0.2, model="y", corr=0.6),
        _trow("d", "REJECTED", win_sim=0.4, tok_sim=0.8, model="y", corr=0.0),
        {**_trow("e", "REJECTED", 0.0, 0.0, model="y"), "targets": 0},
    ]
    out = {e["model"]: e for e in tok.token_summary(rows, draws=20)}
    assert list(out) == ["x", "y", "all"]
    assert out["all"]["auroc_token_simulated_over_different"] == 1.0
    assert out["all"]["ci_token_simulated_over_different"] == [1.0, 1.0]
    assert out["all"]["auroc_window_simulated_over_different"] == 0.5
    assert out["all"]["verified_token_below_window"] == 1.0
    assert out["all"]["rejected_token_below_window"] == 0.0
    assert out["all"]["verified_median_site_corr"] == 0.7
    lonely = tok.token_summary([_trow("a", "VERIFIED", 0.1, 0.1)], draws=10)[0]
    assert lonely["rejected_n"] == 0 and lonely["auroc_token_simulated_kl"] is None


def test_token_measure_reads_ratios_and_raw_kls():
    row = _trow("a", "VERIFIED", win_sim=0.4, tok_sim=0.1, different=2.0, same=0.2)
    assert tok.token_measure(row, "window_simulated_over_different") == pytest.approx(0.2)
    assert tok.token_measure(row, "token_simulated_over_different") == pytest.approx(0.05)
    assert tok.token_measure(row, "same_over_different") == pytest.approx(0.1)
    assert tok.token_measure(row, "token_simulated_kl") == pytest.approx(0.1)


def test_load_or_simulate_uses_cache(tmp_path, monkeypatch):
    rec = tmp_path / "rec.json"
    rec.write_text(
        json.dumps(
            {
                "submission": {
                    "natural_language_explanation": "Fires on dogs.",
                    "identifier": {"pole": "positive"},
                },
                "verdict": {
                    "explanation_scores": {"detection_windows": [{"tokens": ["a", " dog"]}]}
                },
            }
        )
    )
    calls = []

    def fake_simulate(self, explanation, pole, windows):
        calls.append((explanation, pole, windows))
        return tok.SimulationResponse(activations=[tok.TokenActivation(text=0, token=1, value=7)])

    monkeypatch.setattr(tok.TokenSimulator, "simulate", fake_simulate)
    cache_dir = tmp_path / "cache"
    first = tok._load_or_simulate(rec.as_posix(), "deepseek/deepseek-flash", cache_dir)
    second = tok._load_or_simulate(rec.as_posix(), "deepseek/deepseek-flash", cache_dir)
    assert first == second
    assert len(calls) == 1
    assert first["activations"] == [{"text": 0, "token": 1, "value": 7}]


def test_summarise_cli_writes_json(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(r)
            for r in [_trow("a", "VERIFIED", 0.5, 0.1), _trow("b", "REJECTED", 0.5, 0.9)]
        )
        + "\n"
    )
    out = tmp_path / "summary.json"
    result = CliRunner().invoke(
        tok.cli, ["summarise", str(rows), "--out", str(out), "--draws", "20"]
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text())
    assert written[-1]["auroc_token_simulated_over_different"] == 1.0


def test_run_cli_and_scrub_both(tmp_path, monkeypatch):
    root = tmp_path / "wiki"
    rec = root / "openai-community--gpt2/L0/N1-positive/e1.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(
        json.dumps(
            {
                "submission": {
                    "identifier": {"model_name": "openai-community/gpt2", "pole": "positive"},
                    "max_activation": 2.0,
                }
            }
        )
    )
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "record": rec.as_posix(),
                "pole": "openai-community--gpt2/L0/N1-positive",
                "model": "openai-community/gpt2",
                "verdict": "VERIFIED",
                "targets": 2,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(tok.cal, "EXPERIMENTS", root)
    monkeypatch.setattr(
        tok,
        "_load_or_simulate",
        lambda path, model, cache_dir: {"model": model, "activations": []},
    )

    import openinterpretability.cli as oi_cli
    import openinterpretability.core.schemas as schemas
    import openinterpretability.harness.patching.scrubbing as scrubbing
    import openinterpretability.harness.units as units

    windows = [
        SimpleNamespace(tokens=["a", "b"], activations=[0.1, 1.0], judged=True),
        SimpleNamespace(tokens=["c", "d"], activations=[0.2, 0.3], judged=False),
    ]
    fake_record = SimpleNamespace(
        submission=SimpleNamespace(
            identifier=SimpleNamespace(model_name="openai-community/gpt2"),
            max_activation=2.0,
        ),
        verdict=SimpleNamespace(
            status="VERIFIED",
            explanation_scores=SimpleNamespace(detection_windows=windows, seed=0),
        ),
    )
    monkeypatch.setattr(
        schemas.AuditRecord, "model_validate_json", staticmethod(lambda _: fake_record)
    )
    monkeypatch.setattr(oi_cli, "_load_unit_runner", lambda ident, device, dtype: "runner")
    monkeypatch.setattr(units, "submission_unit", lambda sub: SimpleNamespace(skip_first=False))
    monkeypatch.setattr(
        scrubbing,
        "causal_scrub",
        lambda runner, unit, ws, seed, simulated=None: SimpleNamespace(
            targets=2,
            same_kl=0.1,
            different_kl=0.5,
            simulated_kl=0.2 if simulated is None else 0.05,
        ),
    )
    out = tmp_path / "out.jsonl"
    res = CliRunner().invoke(
        tok.cli,
        [
            "run",
            "--out",
            str(out),
            "--source",
            str(source),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--per-cell",
            "1",
            "--workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["window_simulated_kl"] == 0.2
    assert rows[0]["token_simulated_kl"] == 0.05
