"""Memory planning and streamed loads (harness/memory.py): the less common paths."""

from __future__ import annotations

import pytest
import torch

from openinterpretability.harness.runtime import memory


@pytest.fixture
def saved_gpt2(tiny_gpt2, tmp_path):
    path = tmp_path / "gpt2"
    tiny_gpt2.save_pretrained(path)
    return path


def test_free_memory_is_free_ram_and_swap_without_a_budget(monkeypatch):
    import psutil

    monkeypatch.delenv(memory.MEMORY_ENV)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("V", (), {"available": 5}))
    monkeypatch.setattr(psutil, "swap_memory", lambda: type("S", (), {"free": 2}))
    assert memory.available_bytes("cpu") == 7


def test_free_memory_on_a_cuda_device_is_the_gpus_free_memory(monkeypatch):
    monkeypatch.delenv(memory.MEMORY_ENV)
    seen = []

    def mem_get_info(device):
        seen.append(device)
        return 123, 456

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    assert memory.available_bytes("cuda:0") == 123
    assert seen == [torch.device("cuda:0")]


def test_free_memory_is_unknown_when_it_cannot_be_read(monkeypatch):
    import psutil

    def fails():
        raise OSError("unsupported platform")

    monkeypatch.delenv(memory.MEMORY_ENV)
    monkeypatch.setattr(psutil, "virtual_memory", fails)
    assert memory.available_bytes("cpu") is None


def test_weights_bytes_is_the_checkpoint_size_without_a_dtype_to_scale(saved_gpt2):
    class NoDtype:
        pass

    size = memory.checkpoint_bytes(saved_gpt2)
    assert size > 0
    assert memory.weights_bytes(saved_gpt2, NoDtype(), torch.bfloat16) == size
    stored = type("C", (), {"torch_dtype": "float32"})()
    assert memory.weights_bytes(saved_gpt2, stored, "auto") == size
    assert memory.weights_bytes(saved_gpt2, stored, torch.bfloat16) == size // 2


def test_streaming_for_a_non_cuda_device_runs_on_the_cpu(saved_gpt2, monkeypatch, tmp_path,
                                                         capsys):  # fmt: skip
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    memory.request("stream")
    try:
        model = memory.load_causal_lm(str(saved_gpt2), "mps", torch.float32, None)
    finally:
        memory.request("auto")
    assert memory.is_streamed(model)
    assert "Streaming runs on the CPU, not mps." in capsys.readouterr().err
    assert memory._budget_device == "cpu"


def test_open_checkpoint_reads_held_tensors_from_the_loader():
    from accelerate.utils import OffloadedWeightsLoader

    held = torch.arange(6.0).view(2, 3)
    opened = memory.OpenCheckpoint(OffloadedWeightsLoader(state_dict={"w": held}))
    assert torch.equal(opened["w"], held)
    assert torch.equal(opened.slice("w", 1), held[1])
    assert list(opened) == ["w"] and len(opened) == 1
    assert opened.files == {}  # nothing opened from disk


def test_snapshot_downloads_only_the_config_and_safetensors(monkeypatch, tmp_path):
    import huggingface_hub

    seen = {}

    def snapshot_download(name, revision, allow_patterns):
        seen.update(name=name, revision=revision, patterns=allow_patterns)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert memory._snapshot("org/model", "abc") == tmp_path
    assert seen == {"name": "org/model", "revision": "abc",
                    "patterns": ["*.json", "*.safetensors"]}  # fmt: skip


def test_a_snapshot_folder_on_disk_is_used_as_it_is(saved_gpt2):
    assert memory._snapshot(str(saved_gpt2), None) == saved_gpt2


def test_a_model_without_decoder_layers_is_not_supported():
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError

    with pytest.raises(ArchitectureNotSupportedError, match="no decoder layers found on lin"):
        memory._layers_path(torch.nn.Linear(2, 2), "lin")


def test_recomputed_layers_run_plainly_without_gradients(saved_gpt2, monkeypatch, tmp_path):
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    memory.request("stream")
    try:
        model = memory.load_causal_lm(str(saved_gpt2), "cpu", torch.float32, None).eval()
    finally:
        memory.request("auto")
    runner = NeuronHookRunner(model, FakeTokenizer())
    before = runner.run_with_interventions(["abcde"])
    calls = []
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda *a, **k: calls.append(1))
    with memory.recompute_below(runner, 1), torch.no_grad():
        during = runner.run_with_interventions(["abcde"])
    assert not calls  # no backward pass to recompute for
    torch.testing.assert_close(during, before)


def test_stream_device_gb_and_stream_batch_tokens_boundaries():
    from types import SimpleNamespace

    # Pure unit test kills stream_device mutations before any MPS from_pretrained runs.
    assert memory.stream_device("mps") == "cpu"
    assert memory.stream_device("cpu") == "cpu"
    assert memory.stream_device("cuda") == "cuda"
    assert memory.stream_device("cuda:0") == "cuda:0"

    # _gb formats GiB cleanly in plan() reasons.
    gb = 2**30
    decision = memory.plan("auto", 12 * gb, 8 * gb)
    assert decision.reason == "it needs about 12.0 GB and 8.0 GB is free (RAM and swap)"
    assert memory._gb(int(1.5 * gb)) == "1.5 GB"

    # stream_batch_tokens: hidden_size vs n_embd, intermediate_size vs n_inner vs 4*width, dtype.
    # Use intermediate_size != 4 * width so dropping inner changes per_token.
    c_inter = SimpleNamespace(hidden_size=1024, intermediate_size=3072)
    pt_inter = 4 * (4 * 1024 + 3 * 3072)
    got = memory.stream_batch_tokens(c_inter, torch.float32, 2 * pt_inter * 5000 + pt_inter, 100)
    assert got == 5000 and type(got) is int

    # float16 halves per_token compared with float32 (catches _itemsize(None)).
    got16 = memory.stream_batch_tokens(c_inter, torch.float16, pt_inter * 5000, 100)
    assert got16 == 5000

    # GPT-2 style n_embd + n_inner (no hidden_size, no intermediate_size).
    c_gpt = SimpleNamespace(n_embd=512, n_inner=1536)
    pt_gpt = 4 * (4 * 512 + 3 * 1536)
    assert memory.stream_batch_tokens(c_gpt, torch.float32, 2 * pt_gpt * 3000, 100) == 3000

    # Fallback inner = 4 * width when neither intermediate_size nor n_inner is present.
    c_fallback = SimpleNamespace(n_embd=512)
    pt_fb = 4 * (4 * 512 + 3 * 4 * 512)
    assert memory.stream_batch_tokens(c_fallback, torch.float32, 2 * pt_fb * 4000, 100) == 4000

    # Missing width returns floor.
    assert memory.stream_batch_tokens(SimpleNamespace(), torch.float32, 10**9, 2048) == 2048


def test_open_checkpoint_slice_and_locate_safetensors(tmp_path, monkeypatch):
    import safetensors
    from safetensors.torch import save_file

    w = torch.arange(12.0).view(3, 4)
    path = tmp_path / "weights.safetensors"
    save_file({"renamed": w, "direct": w * 2}, path)

    opened_args = []
    real_open = safetensors.safe_open

    def spy_open(p, *args, **kwargs):
        opened_args.append((p, args, kwargs))
        return real_open(p, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", spy_open)

    class StubLoader:
        def __init__(self):
            self.state_dict = {"held": torch.arange(6.0).view(2, 3)}
            self.index = {
                "held": {"safetensors_file": str(path), "weight_name": "renamed"},
                "no_file": {"dtype": "float32"},
                "aliased": {"safetensors_file": str(path), "weight_name": "renamed"},
                "direct": {"safetensors_file": str(path)},
            }

        def __getitem__(self, k):
            return self.state_dict.get(k, torch.full((2, 3), 9.0))

    cp = memory.OpenCheckpoint(StubLoader(), "cpu")
    assert torch.equal(cp.slice("held", 1), torch.tensor([3.0, 4.0, 5.0]))
    assert torch.equal(cp.slice("missing", 0), torch.full((3,), 9.0))
    assert torch.equal(cp.slice("no_file", 0), torch.full((3,), 9.0))
    assert opened_args == []  # none of those should open safetensors

    assert torch.equal(cp.slice("aliased", 2), w[2])
    assert torch.equal(cp.slice("direct", 1), (w * 2)[1])
    assert opened_args == [(str(path), (), {"framework": "pt", "device": "cpu"})]


def test_empty_model_and_load_causal_lm_forward_model_name(monkeypatch, tmp_path):
    import transformers

    from openinterpretability.harness.runtime import moe

    seen_config = []
    seen_model = []
    seen_layers_name = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    def fake_config(name, revision=None):
        seen_config.append((name, revision))
        assert name == "org/m"
        return object()

    def fake_from_config(cfg):
        return DummyModel()

    def fake_from_pretrained(name, **kwargs):
        seen_model.append((name, kwargs))
        assert name == "org/m"
        return DummyModel()

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", fake_from_config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(memory, "_plan_load", lambda *a: memory.MemoryPlan(True, 2, 1, "test"))

    def fake_layers_path(_model, name):
        seen_layers_name.append(name)
        return "layers"

    monkeypatch.setattr(memory, "_layers_path", fake_layers_path)
    monkeypatch.setattr(memory, "keep_checkpoint_open", lambda m, d: None)
    monkeypatch.setattr(memory, "offload_dir", lambda: tmp_path / "offload")
    monkeypatch.setattr(moe, "use_openinterpretability_experts", lambda m: None)

    assert isinstance(memory._empty_model("org/m", "rev1"), DummyModel)
    assert seen_config == [("org/m", "rev1")]

    loaded = memory.load_causal_lm("org/m", "cpu", torch.float32, "rev1")
    assert isinstance(loaded, DummyModel)
    assert seen_config == [("org/m", "rev1"), ("org/m", "rev1")]
    assert seen_model and seen_model[0][0] == "org/m"
    assert seen_layers_name == ["org/m"]


def test_warn_writes_exact_stderr_notice(capsys):
    plan = memory.MemoryPlan(stream=True, need_bytes=20, available_bytes=10, reason="it is huge")
    memory.warn(plan, "org/m")
    assert capsys.readouterr().err == (
        "Streaming org/m from disk, because it is huge. This is much slower: every forward pass "
        "reads its layers from disk. Pass --memory normal to load it whole.\n"
    )


def test_non_streamed_load_records_budget_device(monkeypatch):
    import transformers

    from openinterpretability.harness.runtime import moe

    monkeypatch.setattr(memory, "_budget_device", "other")
    monkeypatch.setattr(memory, "_plan_load", lambda *a: memory.MemoryPlan(False, None, None, ""))
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda name, **kw: torch.nn.Linear(2, 2),
    )
    monkeypatch.setattr(moe, "use_openinterpretability_experts", lambda m: None)
    memory.load_causal_lm("org/m", "cpu", torch.float32, None)
    assert memory._budget_device == "cpu"


def test_stream_rows_uses_intermediate_size_n_inner_and_vocab_size(monkeypatch):
    from types import SimpleNamespace

    def make_runner(config):
        model = torch.nn.Linear(2, 2, device="meta")
        model.config = config
        return SimpleNamespace(model=model)

    # intermediate_size != 4 * hidden_size isolates the intermediate_size lookup.
    c_inter = SimpleNamespace(hidden_size=1024, intermediate_size=8192, vocab_size=0)
    pt_inter = 4 * (4 * 1024 + 3 * 8192)
    monkeypatch.setattr(memory, "available_bytes", lambda: 4 * 10 * pt_inter)
    assert memory.stream_rows(make_runner(c_inter), tokens_per_row=1, default=1, logits=False) == 10

    # n_inner != 4 * n_embd without intermediate_size isolates the GPT-2 n_inner lookup.
    c_gpt = SimpleNamespace(n_embd=512, n_inner=4096, vocab_size=0)
    pt_gpt = 4 * (4 * 512 + 3 * 4096)
    monkeypatch.setattr(memory, "available_bytes", lambda: 4 * 12 * pt_gpt)
    assert memory.stream_rows(make_runner(c_gpt), tokens_per_row=1, default=1, logits=False) == 12

    # Large vocab_size with logits=True dominates per_token and lowers the row count.
    c_vocab = SimpleNamespace(hidden_size=64, intermediate_size=256, vocab_size=100_000)
    pt_vocab = 4 * (4 * 64 + 3 * 256) + 2 * 4 * 100_000
    monkeypatch.setattr(memory, "available_bytes", lambda: 4 * 6 * pt_vocab)
    assert memory.stream_rows(make_runner(c_vocab), tokens_per_row=1, default=1, logits=True) == 6
