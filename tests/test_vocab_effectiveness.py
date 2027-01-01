"""``scripts/vocab_effectiveness.py``: effectiveness and helpfulness against the lens (#8927)."""

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner
from torch import nn

from tests.conftest import FakeTokenizer

_SPEC = importlib.util.spec_from_file_location(
    "vocab_effectiveness", Path(__file__).parents[1] / "scripts" / "vocab_effectiveness.py"
)
ve = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ve)

MODEL = "openai-community/gpt2"


def _record(layer, idx, pole, max_activation=1.0):
    ident = SimpleNamespace(layer=layer, neuron_idx=idx, pole=pole, model_name=MODEL,
                            slug=f"gpt2/L{layer}/N{idx}-{pole}")  # fmt: skip
    return SimpleNamespace(
        submission=SimpleNamespace(identifier=ident, max_activation=max_activation)
    )


@pytest.fixture
def runner(tiny_gpt2):
    from openinterpretability.harness.hooks import NeuronHookRunner

    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _windows(rows=2, tokens=20):
    return [torch.randint(1, 16, (rows, tokens), generator=torch.Generator().manual_seed(1))]


def test_direct_weights_are_the_centred_lens_scores_and_flip_with_the_pole(runner):
    w = ve.direct_weights(runner, 1, 3, "positive")
    norm = runner.final_norm()
    d = runner.neuron_output_direction(1, 3).float()
    expected = runner.model.get_output_embeddings().weight.float() @ ((d - d.mean()) * norm.weight)
    assert torch.allclose(w, expected - expected.mean(), atol=1e-5)
    assert abs(float(w.mean())) < 1e-5
    assert torch.allclose(ve.direct_weights(runner, 1, 3, "negative"), -w, atol=1e-6)


def test_direct_weights_need_no_final_norm(runner, monkeypatch):
    monkeypatch.setattr(runner, "final_norm", lambda: None)
    w = ve.direct_weights(runner, 0, 2, "positive")
    d = runner.neuron_output_direction(0, 2).float()
    raw = runner.model.get_output_embeddings().weight.float() @ d
    assert torch.allclose(w, raw - raw.mean(), atol=1e-5)


def test_norm_scale_reads_an_rms_norm_by_its_root_mean_square():
    class RMSNorm(nn.Module):
        variance_epsilon = 0.0

    x = torch.tensor([[3.0, 4.0]])
    assert float(ve.norm_scale(RMSNorm(), x)) == pytest.approx(math.sqrt(12.5))


def test_helpfulness_is_the_exact_loss_change_when_the_weight_is_removed():
    torch.manual_seed(0)
    n, vocab = 5, 7
    logits = torch.randn(n, vocab)
    strength = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.3])
    scale = torch.tensor([1.0, 2.0, 0.5, 1.0, 1.5])
    targets = torch.tensor([0, 1, 2, 3, 4])
    weights = torch.randn(vocab)
    stats = {}
    ve.accumulate(stats, strength, scale, logits.softmax(-1), targets, weights)
    loss = lambda z: -z.log_softmax(-1)[torch.arange(n), targets]  # noqa: E731
    for j in range(vocab):
        removed = logits.clone()
        removed[:, j] -= strength / scale * weights[j]
        assert float(stats["helpful"][j]) == pytest.approx(
            float((loss(removed) - loss(logits)).sum()), abs=1e-4
        )
    p = logits.softmax(-1)
    fisher = ((strength / scale) ** 2)[:, None] * p * (1 - p)
    assert torch.allclose(stats["fisher"].float(), fisher.sum(0), atol=1e-5)
    assert stats["positions"] == n


def test_accumulate_adds_nothing_when_the_pole_is_off():
    stats = {}
    ve.accumulate(stats, torch.zeros(3), torch.ones(3), torch.full((3, 4), 0.25),
                  torch.zeros(3, dtype=torch.long), torch.ones(4))  # fmt: skip
    assert stats["positions"] == 3
    assert stats["fisher"].tolist() == [0.0] * 4 and stats["helpful"].tolist() == [0.0] * 4


def test_compare_ranks_only_promoted_tokens_and_averages_the_null():
    ranking = {"raw": torch.tensor([3.0, 2.0, 1.0, -5.0, 0.5]),
               "effectiveness": torch.tensor([0.1, 0.2, 0.3, 9.0, 0.4]),
               "helpfulness": torch.tensor([0.4, 0.3, 0.2, 9.0, 0.1]),
               "frequency": torch.tensor([0.0, 0.0, 1.0, 9.0, 0.0]),
               "fisher_mean": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}  # fmt: skip
    ref = torch.tensor([0.0, 0.1, 0.2, 99.0, 0.3])  # token 3 is not promoted, so it never counts
    out = ve.compare(ranking, {"r": ref}, k=1, draws=3)["r"]
    assert out["effectiveness"] == {"overlap": 1.0, "spearman": 1.0}
    assert out["helpfulness"] == {"overlap": 0.0, "spearman": -1.0}
    assert out["raw"]["overlap"] == 0.0 and out["frequency"]["overlap"] in (0.0, 1.0)
    assert 0.0 <= out["null"]["overlap"] <= 1.0 and -1.0 <= out["null"]["spearman"] <= 1.0


def test_summary_rows_leave_out_poles_with_no_ablation_reference():
    full = {r: {"overlap": 1.0, "spearman": 0.5} for r in ve.RANKINGS}
    low = {r: {"overlap": 0.0, "spearman": 0.5} for r in ve.RANKINGS}
    poles = [{"compare": {"clamp_prob": full, "ablation_prob": full}},
             {"compare": {"clamp_prob": low}}]  # fmt: skip
    rows = ve.summary_rows(poles, model="m")
    by = {(r["reference"], r["metric"], r["ranking"]): r for r in rows}
    assert by["ablation_prob", "overlap", "raw"]["n"] == 1
    assert by["clamp_prob", "overlap", "raw"]["n"] == 2
    assert by["clamp_prob", "overlap", "raw"]["mean"] == 0.5
    # The two poles give every ranking the same values, so each paired gain is zero.
    gains = by["clamp_prob", "spearman", "effectiveness"]
    assert gains["gain_over_raw"]["mean"] == gains["gain_over_frequency"]["mean"] == 0.0
    assert {r["reference"] for r in rows} == {"clamp_prob", "ablation_prob"}
    assert ve.summary_rows([], model="m") == []


def test_model_poles_scores_each_pole_against_both_references(runner):
    # Neuron 5 of layer 1 never fires: its input weights are zero and its bias is far below.
    mlp = runner.model.transformer.h[1].mlp.c_fc
    with torch.no_grad():
        mlp.weight[:, 5] = 0.0
        mlp.bias[5] = -50.0
    records = [_record(1, 3, "positive", 2.0), _record(0, 2, "negative", 0.1),
               _record(1, 5, "positive", 1.0)]  # fmt: skip
    rows = ve.model_poles(runner, records, _windows())
    assert [r["slug"] for r in rows] == [r.submission.identifier.slug for r in records]
    first, _, dead = rows
    assert first["positions"] == 2 * 18 and first["active_positions"] > 0
    assert set(first["compare"]) == set(ve.REFERENCES)
    assert set(first["compare"]["clamp_prob"]) == set(ve.RANKINGS)
    assert len(first["top"]["raw"]) == ve.TOP and "ref_ablation_prob" in first["top"]
    assert 0 <= first["raw_top_ineffective"] <= ve.TOP and 0 <= first["raw_top_harmful"] <= ve.TOP
    assert first["depth"] == 1.0
    assert dead["active_positions"] == 0
    assert set(dead["compare"]) == {"clamp_prob", "clamp_logp"}


def test_clamp_change_is_zero_when_the_clamp_is_the_activation_it_replaces(runner):
    # A neuron with zero input weight and zero bias has activation gelu(0) = 0 everywhere.
    mlp = runner.model.transformer.h[0].mlp.c_fc
    with torch.no_grad():
        mlp.weight[:, 4] = 0.0
        mlp.bias[4] = 0.0
    ident = _record(0, 4, "positive").submission.identifier
    out = ve.clamp_change(runner, [[1, 2, 3], [4, 5]], ident, 1e-12)
    assert set(out) == {"logp", "prob"}
    assert out["logp"].abs().max() < 1e-5 and out["prob"].abs().max() < 1e-6
    moved = ve.clamp_change(runner, [[1, 2, 3]], ident, 5.0)
    assert moved["prob"].abs().max() > 0 and abs(float(moved["prob"].sum())) < 1e-5


def test_main_writes_summaries_by_model_and_band_then_the_poles(runner, monkeypatch, tmp_path):
    import openinterpretability.cli as cli
    import openinterpretability.interference.keep as keep
    from openinterpretability.harness.runtime import memory

    records = [_record(1, 3, "positive", 2.0), _record(0, 2, "positive", None)]
    monkeypatch.setattr(cli, "_load_runner", lambda *a, **k: runner)
    monkeypatch.setattr(keep, "verified_records", lambda wiki, model: records)
    monkeypatch.setattr(keep, "sample_windows", lambda tok: _windows())
    asked = []
    monkeypatch.setattr(memory, "request", asked.append)
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(
        ve.main, ["--out", str(out), "--model", MODEL, "--per-model", "5", "--memory", "normal"]
    )
    assert result.exit_code == 0, result.output
    assert asked == ["normal"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    poles = [r for r in rows if r["table"] == "pole"]
    assert len(poles) == 1 and poles[0]["band"] == "late"  # the record with no scale is left out
    summaries = [r for r in rows if r["table"] == "summary"]
    assert {(r["model"], r["band"]) for r in summaries} == {("all", "all"), (MODEL, "all"),
                                                            ("all", "late")}  # fmt: skip


def test_main_joins_the_pole_rows_of_earlier_runs_without_loading_a_model(monkeypatch, tmp_path):
    import openinterpretability.cli as cli

    monkeypatch.setattr(cli, "_load_runner", lambda *a, **k: pytest.fail("no model is loaded"))
    full = {r: {"overlap": 1.0, "spearman": 0.5} for r in ve.RANKINGS}
    earlier = []
    for model, depth in (("a", 0.0), ("b", 1.0)):
        path = tmp_path / f"{model}.jsonl"
        pole = {"table": "pole", "model": model, "depth": depth, "compare": {"clamp_prob": full}}
        summary = {"table": "summary", "model": model}
        path.write_text(json.dumps(summary) + "\n" + json.dumps(pole) + "\n")
        earlier += ["--rows", str(path)]
    out = tmp_path / "all.jsonl"
    result = CliRunner().invoke(ve.main, ["--out", str(out), *earlier])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["band"] for r in rows if r["table"] == "pole"] == ["early", "late"]
    summaries = {(r["model"], r["band"]) for r in rows if r["table"] == "summary"}
    assert summaries == {("all", "all"), ("a", "all"), ("b", "all"), ("all", "early"),
                         ("all", "late")}  # fmt: skip
