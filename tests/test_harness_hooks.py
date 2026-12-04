"""NeuronHookRunner's checks on the model it is given (openinterpretability/harness/hooks.py)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness import hooks as hooks_mod
from openinterpretability.harness.attention_kernels import exact_attention_grads
from openinterpretability.harness.hooks import (
    NeuronHookRunner,
    ablate_head,
    ablate_pole,
    activation_histogram,
    logits_of,
)
from tests.conftest import N_LAYERS, FakeTokenizer, ToyModel


def test_a_tokenizer_without_a_pad_token_pads_with_its_end_token(toy_model):
    tokenizer = SimpleNamespace(pad_token=None, eos_token="<eos>")
    NeuronHookRunner(toy_model, tokenizer)
    assert tokenizer.pad_token == "<eos>"


def test_layers_without_a_known_down_projection_are_refused(toy_model):
    for block in toy_model.model.layers:
        block.mlp = nn.Identity()
    with pytest.raises(ArchitectureNotSupportedError, match=r"down projection under model\.layers"):
        NeuronHookRunner(toy_model)


def test_the_device_is_that_of_the_first_weight_not_left_on_disk(toy_model):
    toy_model.embed.to("meta")  # the first weight is left on disk, as a streamed layer's
    assert NeuronHookRunner(toy_model).device == torch.device("cpu")
    assert next(toy_model.parameters()).device.type == "meta"
    all_meta = ToyModel().to("meta")
    assert NeuronHookRunner(all_meta).device == torch.device("cpu")  # no real weight at all


def test_a_layer_out_of_range_is_an_index_error(toy_model):
    runner = NeuronHookRunner(toy_model)
    with pytest.raises(IndexError, match=f"layer {N_LAYERS} out of range for {N_LAYERS}-layer"):
        runner.down_proj(N_LAYERS)
    with pytest.raises(IndexError, match="layer -1 out of range"):
        runner.attn_out(-1)


def test_an_attention_width_that_the_heads_do_not_divide_is_refused(tiny_gpt2):
    tiny_gpt2.config.n_head = 3  # the output projection is 32 wide
    with pytest.raises(ArchitectureNotSupportedError, match="32 is not a multiple of 3 heads"):
        NeuronHookRunner(tiny_gpt2).head_dim(0)


def test_a_layer_without_a_pre_mlp_norm_is_refused(toy_model):
    with pytest.raises(ArchitectureNotSupportedError, match=r"norm before the MLP.*\[1\]"):
        NeuronHookRunner(toy_model).mlp_norm(1)


def test_a_down_projection_outside_an_mlp_module_has_no_mlp(toy_model):
    for block in toy_model.model.layers:
        block.proj = block.mlp.down_proj
    runner = NeuronHookRunner(toy_model, down_proj_path="proj")
    assert runner.down_proj(0) is toy_model.model.layers[0].mlp.down_proj
    with pytest.raises(ArchitectureNotSupportedError, match="proj is not inside an MLP module"):
        runner.mlp(0)


class _NoAttentions(ToyModel):
    """A model that takes ``output_attentions`` but returns no attention weights."""

    def forward(self, input_ids, attention_mask=None, **_):
        return super().forward(input_ids, attention_mask)


def test_attention_patterns_need_a_model_that_returns_them():
    runner = NeuronHookRunner(_NoAttentions().eval(), FakeTokenizer())
    with pytest.raises(ArchitectureNotSupportedError, match='attn_implementation="eager"'):
        runner.attention_patterns("abc", 0)


def test_ablate_head_ablate_pole_logits_of_and_activation_histogram(monkeypatch):
    # ablate_head: default 0 and typed value replacement without mutating input.
    z = torch.ones(2, 6, dtype=torch.float16)
    z_before = z.clone()
    out0 = ablate_head(1, 2)(z)
    assert torch.equal(z, z_before)
    assert out0[:, 2:4].eq(0).all() and out0[:, :2].eq(1).all() and out0[:, 4:].eq(1).all()

    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    val = torch.tensor([5.0, 6.0], dtype=torch.float32)
    out_v = ablate_head(1, 2, val)(z)
    assert out_v.dtype is torch.float16
    assert torch.equal(out_v[:, 2:4], torch.tensor([[5.0, 6.0], [5.0, 6.0]], dtype=torch.float16))
    assert out_v[:, :2].eq(1).all() and out_v[:, 4:].eq(1).all()

    # ablate_pole: zeroes only the requested pole of the requested neuron without mutating input.
    act = torch.tensor([[2.0, 3.0], [-4.0, -5.0]])
    act_before = act.clone()
    pos_abl = ablate_pole(1, "positive")(act)
    neg_abl = ablate_pole(1, "negative")(act)
    assert torch.equal(act, act_before)
    assert pos_abl.tolist() == [[2.0, 0.0], [-4.0, -5.0]]
    assert neg_abl.tolist() == [[2.0, 3.0], [-4.0, 0.0]]

    # logits_of returns plain tensors as-is.
    plain = torch.tensor([1.0, 2.0])
    assert logits_of(plain) is plain

    # activation_histogram: default bins=30, int input, empty/constant high<=low, min/max, rounding.
    assert len(activation_histogram([0.0, 1.0]).counts) == 30
    empty_h = activation_histogram([], bins=2)
    assert (
        empty_h.bin_edges[0] == 0.0 and empty_h.bin_edges[-1] == 1e-6 and sum(empty_h.counts) == 1
    )
    int_h = activation_histogram([1, 3], bins=2)
    assert int_h.bin_edges == [1.0, 2.0, 3.0] and int_h.counts == [1, 1]
    neg_h = activation_histogram([-3.0, -1.0], bins=2)
    assert neg_h.bin_edges == [-3.0, -2.0, -1.0] and neg_h.counts == [1, 1]
    third_h = activation_histogram([0.0, 1.0], bins=3)
    assert third_h.bin_edges == [0.0, 0.333333, 0.666667, 1.0]


def test_runner_resolution_introspection_and_error_messages(toy_model, monkeypatch):
    # Tokenizer pad_token handling: preserves existing pad_token, fills missing attribute, None.
    tok_existing = SimpleNamespace(pad_token="<pad>", eos_token="<eos>")
    r0 = NeuronHookRunner(toy_model, tok_existing)
    assert tok_existing.pad_token == "<pad>" and r0.model_revision is None
    tok_no_attr = SimpleNamespace(eos_token="<eos>")
    NeuronHookRunner(toy_model, tok_no_attr)
    assert tok_no_attr.pad_token == "<eos>"

    # Explicit layer_path (single layer) and attn_out_path.
    class _Block(nn.Module):
        def __init__(self, conv_like: bool = False):
            super().__init__()
            self.mlp = nn.Module()
            if conv_like:
                self.mlp.down_proj = nn.Module()
                self.mlp.down_proj.weight = nn.Parameter(torch.arange(24.0).view(6, 4))
                self.custom_attn = nn.Module()
                self.custom_attn.weight = nn.Parameter(torch.arange(24.0).view(6, 4))
            else:
                self.mlp.down_proj = nn.Linear(6, 4, bias=False)
                self.mlp.down_proj.weight.data = torch.arange(24.0).view(4, 6)
                self.custom_attn = nn.Linear(6, 4, bias=False)
                self.custom_attn.weight.data = torch.arange(24.0).view(4, 6)
            self.ln_2 = nn.LayerNorm(4)
            self.post_feedforward_layernorm = nn.LayerNorm(4)

    class _CustomModel(nn.Module):
        def __init__(self, conv_like: bool = False):
            super().__init__()
            self.config = SimpleNamespace(num_attention_heads=2)
            self.custom_layers = nn.ModuleList([_Block(conv_like)])
            self.transformer = nn.Module()
            self.transformer.ln_f = nn.LayerNorm(4)

    lin_model = _CustomModel(conv_like=False)
    lin_runner = NeuronHookRunner(
        lin_model, layer_path="custom_layers", attn_out_path="custom_attn"
    )
    assert lin_runner.layer_path == "custom_layers" and lin_runner.n_layers == 1
    assert lin_runner.attn_out(0) is lin_model.custom_layers[0].custom_attn
    assert lin_runner.mlp_norm(0) is lin_model.custom_layers[0].ln_2
    assert lin_runner.mlp_write(0) is lin_model.custom_layers[0].post_feedforward_layernorm
    assert lin_runner.mlp(0) is lin_model.custom_layers[0].mlp
    assert lin_runner.final_norm() is lin_model.transformer.ln_f

    # Fallback paths: mlp_write -> down_proj, final_norm -> None, empty ModuleList refused.
    assert r0.mlp_write(1) is r0.down_proj(1)
    assert r0.final_norm() is None

    class _EmptyLayers(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()

    with pytest.raises(
        ArchitectureNotSupportedError,
        match=r"^Could not find transformer layers on _EmptyLayers; pass layer_path= explicitly\.$",
    ):
        NeuronHookRunner(_EmptyLayers())

    # Exact error messages for missing down_proj and attn_out, plus upper-bound index check.
    bad_down = ToyModel()
    bad_down.model.layers[0].mlp = nn.Identity()
    with pytest.raises(
        ArchitectureNotSupportedError,
        match=(
            r"^Could not find the MLP down projection under model\.layers\[0\]; "
            r"pass down_proj_path= explicitly\.$"
        ),
    ):
        NeuronHookRunner(bad_down)

    with pytest.raises(IndexError, match=f"layer {N_LAYERS} out of range"):
        r0.attn_out(N_LAYERS)
    with pytest.raises(
        ArchitectureNotSupportedError,
        match=(
            r"^Could not find the attention output projection under model\.layers\[0\]; "
            r"pass attn_out_path= explicitly\.$"
        ),
    ):
        r0.attn_out(0)

    # head_dim, head_output_weights, and neuron_output_direction on both Linear and Conv1D shapes.
    loaded_seen = []
    real_loaded = hooks_mod.loaded

    def spy_loaded(mod):
        loaded_seen.append(mod)
        return real_loaded(mod)

    monkeypatch.setattr(hooks_mod, "loaded", spy_loaded)
    conv_model = _CustomModel(conv_like=True)
    conv_runner = NeuronHookRunner(
        conv_model, layer_path="custom_layers", attn_out_path="custom_attn"
    )
    for runner, mod in ((lin_runner, lin_model), (conv_runner, conv_model)):
        d = runner.head_dim(0)
        assert d == 3 and type(d) is int
        with pytest.raises(IndexError, match=r"^head -1 out of range for 2 heads$"):
            runner.head_output_weights(0, -1)
        with pytest.raises(IndexError, match=r"^head 2 out of range for 2 heads$"):
            runner.head_output_weights(0, 2)
        proj = mod.custom_layers[0].custom_attn
        expected_w = proj.weight if hasattr(proj, "in_features") else proj.weight.T
        assert torch.equal(runner.head_output_weights(0, 0), expected_w[:, :3])
        assert torch.equal(runner.head_output_weights(0, 1), expected_w[:, 3:6])
        down = mod.custom_layers[0].mlp.down_proj
        expected_dir = down.weight[:, 2] if hasattr(down, "in_features") else down.weight[2]
        assert torch.equal(runner.neuron_output_direction(0, 2), expected_dir)
    assert all(m is not None for m in loaded_seen) and len(loaded_seen) == 6


def test_encode_and_max_pole_strength(toy_model, monkeypatch):
    # encode: 1D/2D tensor, mapping, missing tokenizer exact error, str/list + kwargs, .to(device).
    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    no_tok = NeuronHookRunner(toy_model)
    assert no_tok.encode(torch.tensor([1, 2, 3]))["input_ids"].shape == (1, 3)
    assert no_tok.encode(torch.tensor([[1, 2]]))["input_ids"].shape == (1, 2)
    assert no_tok.encode({"input_ids": torch.tensor([[1]])})["input_ids"].shape == (1, 1)
    with pytest.raises(ValueError, match=r"^A tokenizer is required to run on text inputs$"):
        no_tok.encode("abc")

    tok_calls = []

    def strict_tok(texts, **kwargs):
        tok_calls.append((texts, kwargs))
        assert kwargs == {"return_tensors": "pt", "padding": True}
        return {"input_ids": torch.ones(len(texts), 2, dtype=torch.long)}

    strict_tok.pad_token = "<pad>"
    tok_runner = NeuronHookRunner(toy_model, strict_tok)
    tok_runner.encode("hello")
    tok_runner.encode(("a", "b"))
    assert tok_calls == [
        (["hello"], {"return_tensors": "pt", "padding": True}),
        (["a", "b"], {"return_tensors": "pt", "padding": True}),
    ]

    # max_pole_strength forwards (text, layer, neuron_idx, pole) and returns float max.
    runner = NeuronHookRunner(toy_model.eval(), FakeTokenizer())
    for pole in ("positive", "negative"):
        want = float(runner.neuron_activations("hello world", 1, 2, pole).max())
        got = runner.max_pole_strength("hello world", 1, 2, pole)
        assert got == want and type(got) is float
    seen = []
    monkeypatch.setattr(
        runner,
        "neuron_activations",
        lambda *a: seen.append(a) or torch.tensor([0.25, 1.75]),
    )
    assert runner.max_pole_strength("txt", 1, 3, "negative") == 1.75
    assert seen == [("txt", 1, 3, "negative")]


def _fused_sdpa_enabled() -> bool:
    """Whether SDPA may use a fused CUDA kernel: flash, memory-efficient or cuDNN."""
    cuda = torch.backends.cuda
    return cuda.flash_sdp_enabled() or cuda.mem_efficient_sdp_enabled() or cuda.cudnn_sdp_enabled()


def test_exact_attention_grads_uses_the_math_kernel_only_for_gradients_on_cuda():
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    assert _fused_sdpa_enabled()
    with exact_attention_grads(cuda):
        assert torch.backends.cuda.math_sdp_enabled() and not _fused_sdpa_enabled()
    assert _fused_sdpa_enabled()  # the block restores the kernels
    with exact_attention_grads(cpu):
        assert _fused_sdpa_enabled()
    with torch.no_grad(), exact_attention_grads(cuda):
        assert _fused_sdpa_enabled()


def test_forward_with_gradients_on_cuda_runs_the_model_in_the_math_kernel(toy_model, monkeypatch):
    runner = NeuronHookRunner(toy_model.eval(), FakeTokenizer())
    fused = []
    real = toy_model.forward

    def spy(*args, **kwargs):
        fused.append(_fused_sdpa_enabled())
        return real(*args, **kwargs)

    monkeypatch.setattr(toy_model, "forward", spy)
    encoded = runner.encode("a b")
    runner.forward(encoded)
    monkeypatch.setattr(NeuronHookRunner, "device", property(lambda _self: torch.device("cuda")))
    logits = runner.forward(encoded)
    with torch.no_grad():
        runner.forward(encoded)
    assert fused == [True, False, True]
    assert logits.shape[:2] == encoded["input_ids"].shape
