"""scripts/train_transcoders.py on a tiny model: sizes from the hooks, checkpoints, TF32.

Colab sessions disconnect, so a run split by ``--resume`` must end with the same weights
as one run with no break (#6042).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from safetensors.torch import load_file

from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import VOCAB, FakeTokenizer

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))  # the script imports its sibling modules by name
_SPEC = importlib.util.spec_from_file_location(
    "train_transcoders", SCRIPTS / "train_transcoders.py"
)
tt = sys.modules["train_transcoders"] = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tt)
helpers = sys.modules["train_transcoders_helpers"]


def _settings(out: Path, **changes):
    options = dict(
        model_name="tiny", revision=None, layers="all", tokens=None, width=16, k=2, k_aux=4,
        aux_coef=1 / 32, dead_after=8, seq_len=16, forward_rows=2, batch=8, lr=1e-3, seed=0,
        device="cpu", dtype="float32", tf32=True, checkpoint_every=1, resume=None,
        scan_corpus=out, out=out,
    )  # fmt: skip
    return tt.Settings(**options | changes)


def _rows(n: int) -> list[list[int]]:
    gen = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (n, 16), generator=gen).tolist()


@pytest.fixture
def tiny_neox():
    """A GPT-NeoX model with Pythia's parallel attention and MLP block."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    config = GPTNeoXConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        vocab_size=VOCAB, max_position_embeddings=64, use_parallel_residual=True,
    )  # fmt: skip
    return GPTNeoXForCausalLM(config).eval()


@pytest.mark.parametrize("arch", ["tiny_gpt2", "tiny_neox"])
def test_trains_and_exports_each_architecture(arch, request, tmp_path):
    runner = NeuronHookRunner(request.getfixturevalue(arch), FakeTokenizer())
    cfg = _settings(tmp_path, checkpoint_every=2)
    torch.manual_seed(0)
    tt.run(runner, cfg, _rows(8), _rows(4), excluded=3)
    for layer in range(runner.n_layers):
        stats = json.loads((tmp_path / f"layer_{layer}.json").read_text())
        assert stats["device_name"] == "cpu"
        assert stats["dtype"] == "float32"
        assert stats["tf32"] is False  # TF32 is for CUDA only
        assert stats["wall_seconds"] > 0
        assert stats["data"]["excluded_scan_docs"] == 3
        weights = load_file(tmp_path / f"layer_{layer}.safetensors")
        assert weights["W_enc"].shape == (32, 16)  # [d_in, width], d_in read from the hooks
        assert weights["W_dec"].shape == (16, 32)
        assert weights["W_skip"].shape == (32, 32)
    log = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert len(log) == 4 * runner.n_layers  # 8 rows, 2 per forward pass
    assert all(row["device_name"] == "cpu" and row["seconds"] >= 0 for row in log)
    assert [row["seconds"] for row in log] == sorted(row["seconds"] for row in log)
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert saved["progress"]["row"] == 8
    assert saved["progress"]["seen"] == 8 * 15  # each row's first token is left out


def test_bfloat16_model_keeps_transcoders_and_adam_in_float32(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2.to(torch.bfloat16), FakeTokenizer())
    cfg = _settings(tmp_path, layers="0", dtype="bfloat16")
    torch.manual_seed(0)
    tt.run(runner, cfg, _rows(4), _rows(4), excluded=0)
    assert (tmp_path / "layer_0.json").exists()
    assert not (tmp_path / "layer_1.json").exists()
    stats = json.loads((tmp_path / "layer_0.json").read_text())
    assert stats["dtype"] == "bfloat16"
    weights = load_file(tmp_path / "layer_0.safetensors")
    assert all(tensor.dtype == torch.float32 for tensor in weights.values())
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert all(tensor.dtype == torch.float32 for tensor in saved["transcoders"][0].values()
               if tensor.is_floating_point())  # fmt: skip
    opt_states = saved["optimizers"][0]["state"].values()
    assert opt_states
    for param_state in opt_states:
        assert param_state["exp_avg"].dtype == torch.float32
        assert param_state["exp_avg_sq"].dtype == torch.float32


def _run_with_break(monkeypatch, runner, cfg, rows, valid, after: int):
    """Run until the ``after``-th training pass ends, as a disconnect would stop it."""
    real, calls = tt.mlp_io, []

    def mlp_io(*args):
        calls.append(1)
        if len(calls) == after + 2:  # the first call reads the sizes
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(tt, "mlp_io", mlp_io)
    with pytest.raises(KeyboardInterrupt):
        tt.run(runner, cfg, rows, valid, excluded=0)
    monkeypatch.setattr(tt, "mlp_io", real)


def test_a_resumed_run_ends_as_an_unbroken_run(tiny_gpt2, tmp_path, monkeypatch):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    rows, valid = _rows(8), _rows(4)
    whole, split = tmp_path / "whole", tmp_path / "split"
    torch.manual_seed(0)
    tt.run(runner, _settings(whole), rows, valid, excluded=0)

    torch.manual_seed(0)
    _run_with_break(monkeypatch, runner, _settings(split), rows, valid, after=2)
    before = torch.load(split / "checkpoint.pt", weights_only=True)["progress"]
    assert before["row"] == 4
    torch.manual_seed(123)  # the checkpoint's random state must replace this one
    tt.run(runner, _settings(split, resume=split / "checkpoint.pt"), rows, valid, excluded=0)

    for layer in range(runner.n_layers):
        a = load_file(whole / f"layer_{layer}.safetensors")
        b = load_file(split / f"layer_{layer}.safetensors")
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
        stats = json.loads((split / f"layer_{layer}.json").read_text())
        assert stats["wall_seconds"] > before["seconds"]

    def steps(path):
        lines = (path / "train.jsonl").read_text().splitlines()
        return [(row["step"], row["layer"], row["fvu"]) for row in map(json.loads, lines)]

    assert steps(split) == steps(whole)  # the resume appends, with no pass twice
    split_seconds = [
        json.loads(line)["seconds"] for line in (split / "train.jsonl").read_text().splitlines()
    ]
    assert split_seconds == sorted(split_seconds)


def test_resume_refuses_a_checkpoint_with_other_settings(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    tt.run(runner, _settings(tmp_path), _rows(4), _rows(4), excluded=0)
    cfg = _settings(tmp_path, k=3, resume=tmp_path / "checkpoint.pt")
    with pytest.raises(ValueError, match=r"other settings.*'k': \(2, 3\)"):
        tt.run(runner, cfg, _rows(4), _rows(4), excluded=0)


def test_resume_refuses_a_checkpoint_missing_a_setting(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    tt.run(runner, _settings(tmp_path), _rows(4), _rows(4), excluded=0)
    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    del state["settings"]["dtype"]
    torch.save(state, path)
    cfg = _settings(tmp_path, resume=path)
    with pytest.raises(ValueError, match=r"other settings.*'dtype': \(None, 'float32'\)"):
        tt.run(runner, cfg, _rows(4), _rows(4), excluded=0)


def test_resume_ignores_the_device_and_tf32(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    tt.run(runner, _settings(tmp_path, tokens=30), _rows(4), _rows(4), excluded=0)
    cfg = _settings(tmp_path, tokens=30, tf32=False, device="auto",
                    resume=tmp_path / "checkpoint.pt")  # fmt: skip
    tt.run(runner, cfg, _rows(4), _rows(4), excluded=0)
    assert json.loads((tmp_path / "layer_0.json").read_text())["tokens"] == 30


@pytest.mark.parametrize(
    ("enabled", "device", "expected", "precision"),
    [(True, "cuda", True, "high"), (False, "cuda", False, "highest"),
     (True, "cpu", False, "highest"), (False, "cpu", False, "highest")],
)  # fmt: skip
def test_tf32_only_on_cuda(enabled, device, expected, precision):
    try:
        assert helpers.set_tf32(enabled, torch.device(device)) is expected
        assert torch.get_float32_matmul_precision() == precision
    finally:
        torch.set_float32_matmul_precision("highest")


def test_device_name_reads_the_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: f"A100 on {device}")
    assert helpers.device_name(torch.device("cuda", 0)) == "A100 on cuda:0"
    assert helpers.device_name(torch.device("cpu")) == "cpu"


def test_checkpoint_keeps_each_gpu_random_state(tmp_path, monkeypatch):
    restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_rng_state_all", lambda: [torch.tensor([7], dtype=torch.uint8)]
    )
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    tc = tt.TopKTranscoder(4, 4, 8, 2, 2, torch.Generator().manual_seed(0))
    opts = {0: torch.optim.Adam(tc.parameters())}
    helpers.save_checkpoint(_settings(tmp_path), {0: tc}, opts, helpers.Progress(row=6))
    cfg = _settings(tmp_path, resume=tmp_path / "checkpoint.pt")
    assert helpers.load_checkpoint(cfg, {0: tc}, opts) == helpers.Progress(row=6)
    assert [state.tolist() for state in restored[0]] == [[7]]


def test_checkpoint_skips_gpu_random_state_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tc = tt.TopKTranscoder(4, 4, 8, 2, 2, torch.Generator().manual_seed(0))
    opts = {0: torch.optim.Adam(tc.parameters())}
    helpers.save_checkpoint(_settings(tmp_path), {0: tc}, opts, helpers.Progress(row=2))
    saved = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert "cuda" not in saved["random"]
    cfg = _settings(tmp_path, resume=tmp_path / "checkpoint.pt")
    assert helpers.load_checkpoint(cfg, {0: tc}, opts) == helpers.Progress(row=2)


def test_main_loads_the_model_in_the_chosen_dtype(tmp_path, monkeypatch):
    import openinterpretability.cli as cli

    loaded, ran = [], []
    runner = type("Runner", (), {"tokenizer": None})()
    monkeypatch.setattr(cli, "_load_runner", lambda *args: loaded.append(args) or runner)
    monkeypatch.setattr(tt, "training_texts", lambda path: (["a"], ["b"], 5))
    monkeypatch.setattr(tt, "sequences", lambda tok, texts, seq_len, seed: [texts])
    monkeypatch.setattr(tt, "run", lambda *args: ran.append(args))
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("")
    args = ["--model", "m", "--layers", "0", "--dtype", "bfloat16", "--no-tf32",
            "--scan-corpus", str(corpus), "--out", str(tmp_path / "out")]  # fmt: skip
    result = CliRunner().invoke(tt.main, args)
    assert result.exit_code == 0, result.output
    assert loaded == [("m", "auto", "bfloat16", None)]
    ((got_runner, cfg, rows, valid_rows, excluded),) = ran
    assert got_runner is runner and rows == [["a"]] and valid_rows == [["b"]] and excluded == 5
    assert (cfg.dtype, cfg.tf32, cfg.checkpoint_every, cfg.resume) == ("bfloat16", False, 100, None)


def test_main_rejects_nonpositive_checkpoint_every(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("")
    args = ["--layers", "0", "--checkpoint-every", "0",
            "--scan-corpus", str(corpus), "--out", str(tmp_path / "out")]  # fmt: skip
    result = CliRunner().invoke(tt.main, args)
    assert result.exit_code != 0
    assert "checkpoint-every" in result.output
