"""The helpers of scripts/lora_keep.py (#6890)."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import lora_keep as lk  # noqa: E402


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.down_proj = nn.Linear(6, 4), nn.Linear(4, 6, bias=False)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])


def test_a_new_adapter_leaves_the_layer_unchanged():
    base = nn.Linear(6, 4)
    layer = lk.LoraLinear(base, 2, 4, torch.Generator().manual_seed(0))
    x = torch.randn(3, 6)
    assert torch.allclose(layer(x), base(x))  # B starts at zero
    assert torch.equal(layer.merged(), torch.zeros(4, 6))


def test_only_the_adapter_trains_and_its_merge_is_the_layer_change():
    base = nn.Linear(6, 4)
    layer = lk.LoraLinear(base, 2, 4, torch.Generator().manual_seed(0))
    assert sorted(n for n, _ in layer.named_parameters()) == ["lora_a", "lora_b"]
    layer.requires_grad_(True)
    assert not layer.weight.requires_grad  # a buffer, so the call leaves it alone
    with torch.no_grad():
        layer.lora_b.copy_(torch.randn(4, 2))
    x = torch.randn(3, 6)
    merged = nn.Linear(6, 4)
    merged.weight.data = base.weight.detach() + layer.merged()
    merged.bias.data = base.bias.detach()
    assert torch.allclose(layer(x), merged(x), atol=1e-5)
    assert layer.scale == 2.0  # alpha 4 over rank 2


def test_a_layer_with_no_bias_stays_without_one():
    layer = lk.LoraLinear(nn.Linear(3, 2, bias=False), 1, 1, torch.Generator().manual_seed(0))
    assert layer.bias is None and layer(torch.ones(1, 3)).shape == (1, 2)


def test_wrap_adapts_only_the_named_layers_and_keys_them_by_weight_name():
    net = Net()
    found = lk.wrap(net, ("q_proj",), seed=0)
    assert sorted(found) == ["blocks.0.q_proj.weight", "blocks.1.q_proj.weight"]
    assert isinstance(net.blocks[0].q_proj, lk.LoraLinear)
    assert isinstance(net.blocks[0].down_proj, nn.Linear)


def test_wrap_names_a_top_level_layer_without_a_leading_dot():
    holder = nn.Module()
    holder.q_proj = nn.Linear(2, 2)
    assert list(lk.wrap(holder, ("q_proj",), 0)) == ["q_proj.weight"]


def test_the_same_seed_gives_the_same_start_and_another_seed_does_not():
    a, b, c = Net(), Net(), Net()
    fa, fb, fc = (lk.wrap(n, ("q_proj",), s) for n, s in ((a, 3), (b, 3), (c, 4)))
    name = "blocks.0.q_proj.weight"
    assert torch.equal(fa[name].lora_a, fb[name].lora_a)
    assert not torch.equal(fa[name].lora_a, fc[name].lora_a)


def test_the_arms_name_the_layers_they_adapt():
    assert set(lk.ARMS["lora_all"]) == set(lk.ARMS["lora_attn"]) | set(lk.ARMS["lora_mlp"])
    assert not set(lk.ARMS["lora_attn"]) & set(lk.ARMS["lora_mlp"])


def test_the_random_null_matches_each_matrix_s_norm_and_rank():
    change = {"a": torch.randn(8, 6), "b": torch.randn(3, 5) * 4}
    out = lk.random_like(change, 2, seed=1)
    for name, tensor in change.items():
        assert out[name].shape == tensor.shape
        assert float(out[name].norm()) == pytest.approx(float(tensor.norm()), rel=1e-5)
        assert int(torch.linalg.matrix_rank(out[name])) <= 2
    assert not torch.equal(out["a"], lk.random_like(change, 2, seed=2)["a"])
    assert torch.equal(out["a"], lk.random_like(change, 2, seed=1)["a"])


def test_the_null_rank_is_cut_to_a_matrix_s_smaller_side():
    out = lk.random_like({"a": torch.randn(2, 9)}, 8, seed=0)
    assert int(torch.linalg.matrix_rank(out["a"])) <= 2


def test_touch_reads_the_neuron_s_row_and_column():
    root = "model.layers.1.mlp."
    weights = {
        f"{root}gate_proj.weight": torch.ones(3, 4),
        f"{root}up_proj.weight": torch.ones(3, 4),
        f"{root}down_proj.weight": torch.ones(4, 3),
    }
    change = {
        f"{root}gate_proj.weight": torch.zeros(3, 4),
        f"{root}up_proj.weight": torch.ones(3, 4),
    }
    change[f"{root}gate_proj.weight"][2] = 1.0
    got = lk.touch(change, weights, 1, 2)
    assert got["touch_in"] == pytest.approx(round(2**0.5 * 2 / (2**0.5 * 2), 6))
    assert got["touch_out"] == 0.0  # the down weight is not adapted
    assert lk.touch(change, weights, 1, 0)["touch_in"] == pytest.approx(0.707107)  # up only


def test_touch_is_zero_for_a_layer_with_no_mlp_change():
    weights = {"model.layers.0.mlp.gate_proj.weight": torch.ones(2, 2),
               "model.layers.0.mlp.up_proj.weight": torch.ones(2, 2),
               "model.layers.0.mlp.down_proj.weight": torch.ones(2, 2)}  # fmt: skip
    assert lk.touch({}, weights, 0, 1) == {"touch_in": 0.0, "touch_out": 0.0}


def test_touch_reads_the_down_weight_column():
    down = "model.layers.0.mlp.down_proj.weight"
    got = lk.touch({down: torch.ones(2, 2)}, {down: torch.ones(2, 2) * 2,
                   "model.layers.0.mlp.gate_proj.weight": torch.ones(2, 2),
                   "model.layers.0.mlp.up_proj.weight": torch.ones(2, 2)}, 0, 0)  # fmt: skip
    assert got == {"touch_in": 0.0, "touch_out": 0.5}


def test_with_touch_adds_the_fields_to_each_pole_row_but_not_the_summary():
    class Ident:
        slug, layer, neuron_idx = "m/L0/N1-positive", 0, 1

    class Sub:
        identifier = Ident()

    class Record:
        submission = Sub()

    down = "model.layers.0.mlp.down_proj.weight"
    rows = [{"table": "summary"}, {"table": "pole", "slug": "m/L0/N1-positive"}]
    lk.with_touch(rows, [Record()], {down: torch.ones(2, 2)}, {down: torch.ones(2, 2)})
    assert "touch_out" not in rows[0] and rows[1]["touch_out"] == 1.0
