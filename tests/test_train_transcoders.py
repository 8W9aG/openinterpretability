"""scripts/train_transcoders.py on a tiny model: sizes from the hooks, checkpoints, TF32.

Colab sessions disconnect, so a run split by ``--resume`` must end with the same weights
as one run with no break (#6042).
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import click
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
THRESHOLD_SCALES = sys.modules["topk_transcoder"].THRESHOLD_SCALES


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
        threshold = weights["threshold"]
        assert threshold.shape == (16,)
        assert stats["threshold"]["scale"] in THRESHOLD_SCALES
        assert stats["threshold"]["rule"] == "per-latent top-k firing rate, times one scale"
        assert stats["threshold"]["median"] == pytest.approx(float(threshold.median()), abs=1e-4)
        assert stats["threshold"]["max"] == pytest.approx(float(threshold.max()), abs=1e-4)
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


# Each Colab notebook, with the values that its cells must give. These are the GPU in
# the notebook's metadata, the text that its intro must contain, and the run's settings.
COLAB_NOTEBOOKS = {
    "qwen2.5-1.5b": dict(
        path=SCRIPTS / "train_transcoders_qwen2.5-1.5b_colab.ipynb",
        gpu="A100",
        intro=("A100", "H100", "3.5 hours", "12,241 s"),
        run="qwen2.5-1.5b-transcoders",
        model="Qwen/Qwen2.5-1.5B",
        seq_len=1024,
        width=24_576,
    ),
    "gpt2": dict(
        path=SCRIPTS / "train_transcoders_gpt2_colab.ipynb",
        gpu="H100",
        intro=("H100", "5 minutes", "position 128", "sackfield/gpt2-small-transcoders-1024"),
        run="gpt2-small-transcoders-1024",
        model="openai-community/gpt2",
        seq_len=1024,
        width=24_576,
    ),
    "pythia-70m": dict(
        path=SCRIPTS / "train_transcoders_pythia-70m_colab.ipynb",
        gpu="H100",
        intro=(
            "H100",
            "1 minute",
            "parallel block",
            "pythia-70m-deduped",
            "sackfield/pythia-70m-transcoders",
        ),
        run="pythia-70m-transcoders",
        model="EleutherAI/pythia-70m",
        seq_len=1024,
        width=8_192,
    ),
}
colab_notebooks = pytest.mark.parametrize(
    "notebook", COLAB_NOTEBOOKS.values(), ids=COLAB_NOTEBOOKS.keys()
)


def _cell_source(cell: dict) -> str:
    return "".join(cell["source"])


def _python_lines(cell: dict) -> str:
    lines = _cell_source(cell).splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith(("!", "%")))


def test_train_layer_frees_gradients_after_step(tmp_path):
    cfg = _settings(tmp_path, batch=8)
    tc = tt.TopKTranscoder(4, 4, 8, 2, 2, torch.Generator().manual_seed(0))
    opt = torch.optim.Adam(tc.parameters(), lr=cfg.lr)
    x = torch.randn(16, 4)
    y = torch.randn(16, 4)
    order = torch.randperm(16)
    tt.train_layer(cfg, tc, opt, (x, y), order, step=0, steps=4)
    assert all(p.grad is None for p in tc.parameters())


def test_mlp_io_disables_use_cache_and_stages_on_cpu(tiny_gpt2, monkeypatch):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    seen_kwargs: list[dict] = []
    real_forward = runner.model.forward

    def spy_forward(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(runner.model, "forward", spy_forward)
    io = tt.mlp_io(runner, _rows(2), [0, 1])
    assert seen_kwargs[-1]["use_cache"] is False
    for x, y in io.values():
        assert x.device.type == "cpu" and y.device.type == "cpu"

    # A model without a config.use_cache attribute must not receive use_cache.
    monkeypatch.delattr(runner.model, "config")
    tt.mlp_io(runner, _rows(2), [0])
    assert "use_cache" not in seen_kwargs[-1]


@colab_notebooks
def test_colab_notebook_structure_and_empty_outputs(notebook):
    raw = notebook["path"].read_bytes()
    assert raw.endswith(b"\n")
    nb = json.loads(raw.decode("utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == notebook["gpu"]

    cells = nb["cells"]
    assert cells[0]["cell_type"] == "markdown"
    intro = _cell_source(cells[0])
    for text in notebook["intro"]:
        assert text in intro
    assert "MyDrive/openinterpretability/corpus.jsonl" in intro

    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) == 5
    for cell in code_cells:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None


@colab_notebooks
def test_colab_notebook_command_matches_trainer(notebook, tmp_path):
    nb = json.loads(notebook["path"].read_text(encoding="utf-8"))
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    settings_code = _python_lines(code_cells[0])
    train_code = _python_lines(code_cells[3])

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    probe = tmp_path / "probe_cmd.py"
    probe.write_text(
        "import json, pathlib, shlex\n"
        f"{settings_code}\n"
        f"OUT = pathlib.Path({str(out)!r})\n"
        f"CORPUS = pathlib.Path({str(corpus)!r})\n"
        f"{train_code}\n"
        "print(json.dumps({'branch': BRANCH, 'run': RUN, 'width': WIDTH, 'k': K, "
        "'layers': LAYERS, 'extra': EXTRA, 'args': args, 'cmd': cmd}))\n",
        encoding="utf-8",
    )

    first = json.loads(subprocess.check_output([sys.executable, str(probe)], text=True))
    assert first["branch"] == "main"
    assert first["run"] == notebook["run"]
    assert first["width"] == notebook["width"]
    assert first["k"] == 32
    assert first["layers"] == "all"
    assert first["extra"] == []
    assert "pipefail" in first["cmd"]
    assert "train.log" in first["cmd"]

    ctx = tt.main.make_context("train_transcoders.py", list(first["args"]))
    assert ctx.params["model_name"] == notebook["model"]
    assert ctx.params["seq_len"] == notebook["seq_len"]
    assert ctx.params["layers"] == "all"
    assert ctx.params["width"] == notebook["width"]
    assert ctx.params["k"] == 32
    assert ctx.params["device"] == "cuda"
    assert ctx.params["tf32"] is True
    assert ctx.params["resume"] is None

    checkpoint = out / "checkpoint.pt"
    checkpoint.write_bytes(b"")
    resumed = json.loads(subprocess.check_output([sys.executable, str(probe)], text=True))
    ctx_resumed = tt.main.make_context("train_transcoders.py", list(resumed["args"]))
    assert ctx_resumed.params["resume"] == checkpoint


@colab_notebooks
def test_colab_notebook_summary_cell(notebook, tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    out = tmp_path / "run"
    torch.manual_seed(0)
    tt.run(runner, _settings(out), _rows(4), _rows(4), excluded=0)

    nb = json.loads(notebook["path"].read_text(encoding="utf-8"))
    summary_code = _python_lines([cell for cell in nb["cells"] if cell["cell_type"] == "code"][-1])

    script = tmp_path / "summary.py"
    script.write_text(
        f"import pathlib\nOUT = pathlib.Path({str(out)!r})\n{summary_code}\n",
        encoding="utf-8",
    )
    rendered = subprocess.check_output([sys.executable, str(script)], text=True)
    layer0 = json.loads((out / "layer_0.json").read_text(encoding="utf-8"))
    assert "Model: tiny" in rendered
    assert "GPU: cpu" in rendered
    assert f"{layer0['jumprelu']['explained_variance']:.4f}" in rendered
    assert f"{layer0['jumprelu']['mean_l0']:.2f}" in rendered
    assert "%" in rendered

    (out / "train.jsonl").unlink()
    without_log = subprocess.check_output([sys.executable, str(script)], text=True)
    assert "n/a" in without_log

    empty = tmp_path / "empty"
    empty.mkdir()
    empty_script = tmp_path / "summary_empty.py"
    empty_script.write_text(
        f"import pathlib\nOUT = pathlib.Path({str(empty)!r})\n{summary_code}\n",
        encoding="utf-8",
    )
    failed = subprocess.run(
        [sys.executable, str(empty_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    assert "No layer_*.json found" in failed.stderr


def _identity_transcoder(n: int, k: int):
    """A transcoder whose pre-activations are its inputs: ``pre(x) == x``."""
    tc = tt.TopKTranscoder(n, n, n, k, k, torch.Generator().manual_seed(0))
    with torch.no_grad():
        tc.w_enc.copy_(torch.eye(n))
    return tc


def test_rate_thresholds_fire_each_latent_as_often_as_topk():
    # k = 1: top-k fires latent j only where j is the token's largest pre-activation.
    x = torch.tensor([
        [3.0, 1.0, -1.0, 0.5],
        [2.0, 2.5, -1.0, 0.5],
        [4.0, 0.5, -2.0, 0.5],
        [1.0, 0.2, -1.0, 0.5],
    ])  # fmt: skip
    tc = _identity_transcoder(4, 1)
    thresholds = tc.rate_thresholds(x, chunk=3)  # two chunks
    # Latent 0 fires 3 times (3, 4 and 1); halfway between its 3rd (2.0) and 4th (1.0).
    # Latent 1 fires once (2.5); halfway between 2.5 and its 2nd (1.0).
    # Latents 2 and 3 never fire: their largest value, at least 0.
    assert thresholds.tolist() == pytest.approx([1.5, 1.75, 0.0, 0.5])
    acts = (x > thresholds).sum(0)
    assert acts[:2].tolist() == [3, 1]


def test_rate_thresholds_when_a_latent_fires_on_every_token():
    x = torch.tensor([[2.0, -1.0], [1.0, -2.0], [3.0, -1.5]])
    thresholds = _identity_transcoder(2, 1).rate_thresholds(x)
    # Latent 0 fires on all 3 tokens: halfway between its smallest (1.0) and 0.
    assert thresholds.tolist() == pytest.approx([0.5, 0.0])
    assert bool((x[:, 0] > thresholds[0]).all())


def test_thresholds_for_takes_the_scale_with_the_best_explained_variance(monkeypatch):
    tc = _identity_transcoder(4, 2)
    rate = torch.tensor([1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(tt.TopKTranscoder, "rate_thresholds", lambda self, x: rate)
    best = {1.5: 0.9, 2.0: 0.9}  # a tie goes to the smaller scale

    def evaluate(self, x, y, threshold):
        scale = float(threshold[0])
        return {"explained_variance": best.get(scale, 0.5)}

    monkeypatch.setattr(tt.TopKTranscoder, "evaluate", evaluate)
    thresholds, scale = tc.thresholds_for(torch.zeros(2, 4), torch.zeros(2, 4))
    assert scale == 1.5
    assert thresholds.tolist() == pytest.approx((rate * 1.5).tolist())


def test_thresholds_for_stops_a_token_that_fires_every_latent():
    # Top-k (k = 1) fires one latent per token. Token 3 has every pre-activation high,
    # so with the rate thresholds alone the JumpReLU fires all four latents on it.
    x = torch.tensor([
        [2.0, 0.1, 0.1, 0.1],
        [0.1, 2.0, 0.1, 0.1],
        [0.1, 0.1, 2.0, 0.1],
        [0.1, 0.1, 0.1, 2.0],
        [3.5, 3.0, 3.0, 3.0],
    ])  # fmt: skip
    tc = _identity_transcoder(4, 1)
    with torch.no_grad():
        tc.w_skip.zero_()
        tc.w_dec.copy_(torch.eye(4))
    y = torch.zeros_like(x)
    y[torch.arange(4), torch.arange(4)] = 2.0
    y[4, 0] = 3.5
    thresholds, scale = tc.thresholds_for(x, y)
    assert scale > 1
    rate = tc.rate_thresholds(x)
    assert (
        tc.evaluate(x, y, thresholds)["explained_variance"]
        > tc.evaluate(x, y, rate)["explained_variance"]
    )


def test_export_writes_each_latents_threshold(tmp_path):
    tc = _identity_transcoder(3, 1)
    with torch.no_grad():
        tc.scale_in.fill_(2.0)
        tc.scale_out.fill_(4.0)
    thresholds = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64)
    weights = tc.export(thresholds)
    assert weights["threshold"].dtype == torch.float32
    assert weights["threshold"].tolist() == [0.5, 1.0, 1.5]


def _fake_evaluate(jumprelu_ev: float):
    def evaluate(self, x, y, threshold):
        ev = 0.9 if threshold is None else jumprelu_ev
        return {"explained_variance": ev, "mean_l0": 2.0, "fired_share": 1.0}

    return evaluate


@pytest.mark.parametrize("jumprelu_ev", [0.9 - tt.MAX_EV_DROP, 0.8])
def test_layer_within_the_ev_drop_gets_weights(jumprelu_ev, tiny_gpt2, tmp_path, monkeypatch):
    monkeypatch.setattr(tt.TopKTranscoder, "evaluate", _fake_evaluate(jumprelu_ev))
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    tt.run(runner, _settings(tmp_path, layers="0"), _rows(4), _rows(4), excluded=0)
    assert (tmp_path / "layer_0.safetensors").exists()
    stats = json.loads((tmp_path / "layer_0.json").read_text())
    assert stats["ev_drop"] == pytest.approx(0.9 - jumprelu_ev)


def test_layer_that_loses_ev_in_conversion_gets_no_weights(tiny_gpt2, tmp_path, monkeypatch):
    monkeypatch.setattr(tt.TopKTranscoder, "evaluate", _fake_evaluate(-2.46))
    stale = tmp_path / "layer_1.safetensors"
    stale.write_bytes(b"from an earlier run")
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    with pytest.raises(click.ClickException, match=r"layers 0, 1: no weights written"):
        tt.run(runner, _settings(tmp_path), _rows(4), _rows(4), excluded=0)
    for layer in (0, 1):
        assert not (tmp_path / f"layer_{layer}.safetensors").exists()
        stats = json.loads((tmp_path / f"layer_{layer}.json").read_text())
        assert stats["ev_drop"] == pytest.approx(3.36)
