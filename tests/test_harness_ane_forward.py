import copy
import math

import torch

from openinterpretability.harness.ane import forward
from tests.conftest import VOCAB
from tests.test_ane import tiny_qwen2

__all__ = ["tiny_qwen2"]  # the fixture, used by name below

IDS = torch.randint(0, VOCAB, (2, 16), generator=torch.Generator().manual_seed(3))


def hf_layer1_activations(model):
    seen = []
    write = model.transformer.h[1].mlp.c_proj
    handle = write.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    with torch.no_grad():
        model(IDS)
    handle.remove()
    return seen[0]


def test_a_later_gpt2_chunk_reads_the_residual_stream_of_the_first(tiny_gpt2):
    first = forward.ToLayer(copy.deepcopy(tiny_gpt2), 0, 2, 16, resid_out=True).eval()
    with torch.no_grad():
        resid = first(IDS)
        second = forward.ToLayer(copy.deepcopy(tiny_gpt2), 1, 2, 16, start=1, sample=resid)
        acts = second.eval()(resid)
    assert resid.shape == (2, 16, 32)
    assert "positions" not in forward.shape_inputs(tiny_gpt2.config, 16, start=1)
    assert torch.allclose(acts, hf_layer1_activations(tiny_gpt2), atol=1e-5, rtol=1e-4)


def test_a_projection_with_a_large_output_gets_a_smaller_scale(tiny_gpt2):
    with torch.no_grad():
        tiny_gpt2.transformer.h[0].ln_1.weight.mul_(1e4)  # c_attn's inputs become huge
    rms = float(tiny_gpt2.transformer.h[0].attn.c_attn.weight.detach().pow(2).mean().sqrt())
    net = forward.ToLayer(copy.deepcopy(tiny_gpt2), 0, 2, 16)
    c_attn = net.body.h[0].attn.c_attn
    assert isinstance(c_attn, forward.Rescaled)
    assert c_attn.scale < 2.0 ** round(math.log2(forward.WEIGHT_RMS / rms))


def test_a_qwen2_chain_with_its_inputs_by_position_matches_hf(tiny_qwen2):
    # The traced model gets its other inputs by position, in the order of names().
    first = forward.ToLayer(copy.deepcopy(tiny_qwen2), 0, 2, 16, resid_out=True).eval()
    with torch.no_grad():
        resid = first(IDS, *first.extra.values())
        second = forward.ToLayer(copy.deepcopy(tiny_qwen2), 1, 2, 16, start=1, sample=resid)
        acts = second.eval()(resid, *second.extra.values())
    assert first.names() == ["mask", "cos", "sin"]
    assert resid.shape == (2, 16, 32)
    seen = []
    write = tiny_qwen2.model.layers[1].mlp.down_proj
    handle = write.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    with torch.no_grad():
        tiny_qwen2(IDS)
    handle.remove()
    assert torch.allclose(acts, seen[0], atol=1e-5, rtol=1e-4)


def test_shape_inputs_calibration_rms_attend_forward_and_rescale_edges(tiny_gpt2, tiny_qwen2):
    from types import SimpleNamespace

    import pytest
    from torch import nn

    # shape_inputs: default start=0 includes int32 positions; rope_theta attribute fallback.
    g_in = forward.shape_inputs(tiny_gpt2.config, 8)
    assert "positions" in g_in and g_in["positions"].dtype is torch.int32
    q_cfg = SimpleNamespace(
        model_type="qwen2", hidden_size=8, num_attention_heads=2, rope_theta=500000.0
    )
    q_in = forward.shape_inputs(q_cfg, 4)
    assert q_in["cos"].shape == (4, 4) and q_in["sin"].shape == (4, 4)

    # calibration_ids: uses n_positions, exact seed 1, lower bound 0 (vocab_size=2 includes 0).
    cal_cfg = SimpleNamespace(n_positions=8, max_position_embeddings=64, vocab_size=2)
    cal = forward.calibration_ids(cal_cfg)
    want_cal = torch.randint(0, 2, (4, 8), generator=torch.Generator().manual_seed(1))
    assert torch.equal(cal, want_cal) and int(cal.min()) == 0

    # ToLayer(start=1) passes start to shape_inputs (no "positions" on GPT-2 chunk 1).
    g_chunk1 = forward.ToLayer(
        copy.deepcopy(tiny_gpt2), 1, 2, 16, start=1, sample=torch.zeros(2, 16, 32)
    )
    assert "positions" not in g_chunk1.extra

    # ToLayer.rms: per-row amax(-1) and clamp_min(1e-6) keep 1e-25 finite (underflows if /1.0).
    q_net = forward.ToLayer(copy.deepcopy(tiny_qwen2), 0, 2, 16)
    q_net.eps_root = 0.0
    extreme = torch.tensor([[1e-25, 2e-25], [1e25, 2e25]], dtype=torch.float32)
    rms_out = q_net.rms(extreme, torch.ones(2))
    assert torch.isfinite(rms_out).all()

    # ToLayer.attend and forward: default extra=None vs custom extra changes output; strict zip.
    g_net = forward.ToLayer(copy.deepcopy(tiny_gpt2), 0, 2, 4).eval()
    q_zero = torch.zeros(2, 4, 32)
    k_val = torch.randn(2, 4, 32, generator=torch.Generator().manual_seed(0))
    v_val = torch.randn(2, 4, 32, generator=torch.Generator().manual_seed(1))
    a_default = g_net.attend(q_zero, k_val, v_val)
    a_unmasked = g_net.attend(q_zero, k_val, v_val, {"mask": torch.zeros(4, 4)})
    assert not torch.allclose(a_default, a_unmasked)

    ids4 = IDS[:, :4]
    zero_mask = torch.zeros(4, 4)
    g_causal = g_net(ids4, g_net.extra["mask"], g_net.extra["positions"])
    g_open = g_net(ids4, zero_mask, g_net.extra["positions"])
    assert not torch.allclose(g_causal, g_open)
    with pytest.raises(ValueError):
        g_net(ids4, g_net.extra["mask"])  # missing positions: strict=True

    q4 = forward.ToLayer(copy.deepcopy(tiny_qwen2), 0, 2, 4).eval()
    q_causal = q4(ids4, q4.extra["mask"], q4.extra["cos"], q4.extra["sin"])
    q_open = q4(ids4, zero_mask, q4.extra["cos"], q4.extra["sin"])
    assert not torch.allclose(q_causal, q_open)

    # rescale_projections: skipped layer before active layer, exact WEIGHT_RMS/rms, OUTPUT_PEAK cap.
    class _ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # unused.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # exact rms scaling.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # zero peak.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # capped to scale 8.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # capped to scale 1.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # scale below 1 stays put.
                    nn.Sequential(nn.Linear(2, 2, bias=False)),  # small peak, large scale.
                ]
            )
            with torch.no_grad():
                for i in (1, 2, 4):
                    self.blocks[i][0].weight.fill_(forward.WEIGHT_RMS / 4.0)  # raw scale = 4
                self.blocks[3][0].weight.fill_(forward.WEIGHT_RMS / 16.0)  # raw scale = 16
                self.blocks[5][0].weight.fill_(forward.WEIGHT_RMS * 2.0)  # raw scale = 0.5
                self.blocks[6][0].weight.fill_(forward.WEIGHT_RMS / 8192.0)  # raw scale = 8192

        def forward(self, x):
            self.blocks[1][0](torch.ones(1, 2))  # small peak -> scale stays 4.0
            self.blocks[2][0](torch.zeros(1, 2))  # peak == 0 -> skips cap without ZeroDivisionError
            # peak = OUTPUT_PEAK / 9.0 -> floor(log2(9)) = 3 -> cap = 2**3 = 8.0 (not 2*3=6 or 16)
            v_eight = forward.OUTPUT_PEAK / (9.0 * 2.0 * (forward.WEIGHT_RMS / 16.0))
            self.blocks[3][0](torch.full((1, 2), v_eight))
            # huge peak > OUTPUT_PEAK -> clamped at 1.0
            self.blocks[4][0](torch.full((1, 2), 1e6))
            # raw scale 0.5 with huge peak -> stays 0.5 (not raised to 1.0)
            self.blocks[5][0](torch.full((1, 2), 1e6))
            # peak = 0.5 <= 1 with raw scale 8192 -> peak*8192=4096 > 2048 -> capped to 4096
            v_half = 0.5 / (2.0 * (forward.WEIGHT_RMS / 8192.0))
            self.blocks[6][0](torch.full((1, 2), v_half))
            return x

    toy = _ToyNet()
    forward.rescale_projections(toy, toy.blocks, torch.zeros(1, 2))
    assert not isinstance(toy.blocks[0][0], forward.Rescaled)
    assert toy.blocks[1][0].scale == 4.0
    assert toy.blocks[2][0].scale == 4.0
    assert toy.blocks[3][0].scale == 8.0
    assert toy.blocks[4][0].scale == 1.0
    assert toy.blocks[5][0].scale == 0.5
    assert toy.blocks[6][0].scale == 4096.0


def test_gpt2_inverse_layer_idx_scaling_matches_hf():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=VOCAB,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        scale_attn_by_inverse_layer_idx=True,
    )
    model = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        # Amplify qkv weights so attention scores differ sharply when divided by layer_idx + 1.
        model.transformer.h[1].attn.c_attn.weight.mul_(10.0)
    net = forward.ToLayer(copy.deepcopy(model), 1, 2, 16).eval()
    with torch.no_grad():
        acts = net(IDS)
    expected = hf_layer1_activations(model)
    assert torch.allclose(acts, expected, atol=1e-5, rtol=1e-4)

    # Disabling the flag changes layer 1's activations, proving inv_scale=2.0 took effect.
    unscaled = copy.deepcopy(model)
    unscaled.config.scale_attn_by_inverse_layer_idx = False
    with torch.no_grad():
        plain = forward.ToLayer(unscaled, 1, 2, 16).eval()(IDS)
    assert not torch.allclose(acts, plain, atol=1e-3, rtol=1e-2)
