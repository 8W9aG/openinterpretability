"""``scripts/base_instruct_layer21.py``: layer-21 template-position diagnostics (#15427)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "base_instruct_layer21", _SCRIPTS / "base_instruct_layer21.py"
)
l21 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(l21)

from base_instruct_measure import template_positions  # noqa: E402


def test_template_token_types_partition_template_positions():
    tokens = [
        "<|im_start|>",
        "system",
        "Ċ",
        "You",
        "are",
        "<|im_end|>",
        "Ċ",
        "<|im_start|>",
        "user",
        "Ċ",
        "Hi",
        "<|im_end|>",
        "Ċ",
        "<|im_start|>",
        "assistant",
        "Ċ",
        "Hello",
        "<|im_end|>",
    ]
    got = l21.template_token_types(tokens)
    assert got == {
        "im_start_pos0": [0],
        "im_start_later": [7, 13],
        "role": [1, 8, 14],
        "newline_after_role": [2, 9, 15],
        "im_end": [5, 11, 17],
        "newline_after_im_end": [6, 12],
    }
    flat = [p for positions in got.values() for p in positions]
    assert len(flat) == len(set(flat))  # disjoint
    assert sorted(flat) == template_positions(tokens)
    assert l21.template_token_types(["<|im_start|>"])["role"] == []
    assert l21.template_token_types(["<|im_start|>", "user"])["newline_after_role"] == []


def test_constant_sources_and_type_mean_tensor():
    acts = [
        torch.tensor([[10.0, -2.0], [2.0, 0.0], [0.0, 0.0]]),
        torch.tensor([[14.0, -4.0], [6.0, 2.0], [9.0, 9.0]]),
    ]
    t0 = {k: [] for k in l21.TOKEN_TYPES} | {"im_start_pos0": [0], "role": [1]}
    consts = l21.constant_sources(acts, [t0, t0])
    assert consts["template_mean"].tolist() == pytest.approx([8.0, -1.0])
    assert consts["type_means"]["im_start_pos0"].tolist() == pytest.approx([12.0, -3.0])
    assert consts["type_means"]["role"].tolist() == pytest.approx([4.0, 1.0])
    assert consts["type_means"]["im_end"].tolist() == [0.0, 0.0]

    filled = l21.type_mean_tensor(t0, consts["type_means"], 3)
    assert filled[0].tolist() == pytest.approx([12.0, -3.0])
    assert filled[1].tolist() == pytest.approx([4.0, 1.0])
    assert filled[2].tolist() == [0.0, 0.0]


def test_pole_activation_stats_separates_pos0_and_rest_by_pole_sign():
    inst = [torch.tensor([[-5.0, 3.0], [-1.0, 1.0]])]
    base = [torch.tensor([[-1.0, 2.0], [2.0, 1.0]])]
    types = [{k: [] for k in l21.TOKEN_TYPES} | {"im_start_pos0": [0], "role": [1]}]
    stats = l21.pole_activation_stats([(0, "negative"), (1, "positive")], inst, base, types)
    assert stats[0]["pos0_inst_mean"] == pytest.approx(5.0)
    assert stats[0]["pos0_base_mean"] == pytest.approx(1.0)
    assert stats[0]["pos0_delta"] == pytest.approx(4.0)
    assert stats[0]["rest_inst_mean"] == pytest.approx(1.0)
    assert stats[0]["rest_base_mean"] == pytest.approx(0.0)  # +2 clamped to 0 for negative pole
    assert stats[1]["pos0_delta"] == pytest.approx(1.0)


def test_build_patches_and_batched_kl_typed():
    poles = [(0, "positive"), (567, "negative")]
    seq, width = 3, 568
    inst = torch.zeros(seq, width)
    inst[0, 567] = -4.0
    inst[1, 0] = 3.0
    base = torch.zeros(seq, width)
    types = {k: [] for k in l21.TOKEN_TYPES} | {"im_start_pos0": [0], "role": [1]}
    conv = {
        "ids": torch.zeros(1, seq, dtype=torch.long),
        "target": torch.zeros(seq, 4),
        "inst": inst,
        "base_acts": base,
        "other": -inst,
        "read": torch.tensor([0, 1]),
        "types": types,
    }
    consts = l21.constant_sources([inst], [types])

    inst_patches = l21._build_instruct_patches(conv, poles, consts)
    assert "const_template_mean" in inst_patches
    assert "sink_only_pos0" in inst_patches
    assert "without_sink" in inst_patches
    # Sink-only at pos0 restores neuron 567 at pos0 and leaves neuron 0 at base (0).
    out = inst_patches["sink_only_pos0"](inst.unsqueeze(0))
    assert out[0, 0, 567].item() == pytest.approx(-4.0)
    assert out[0, 1, 0].item() == pytest.approx(0.0)

    base_patches = l21._build_base_patches(conv, poles, consts)
    assert "none" in base_patches and base_patches["none"] is None
    assert "sink_only_pos0" not in l21._build_instruct_patches(conv, [(0, "positive")], consts)
    assert "sink_only" not in l21._build_base_patches(conv, [(0, "positive")], consts)

    def run(ids, interventions):
        act = torch.zeros(ids.shape[0], ids.shape[1], width)
        _ = interventions[l21.LAYER](act)
        return torch.zeros(ids.shape[0], ids.shape[1], 4)

    runner = SimpleNamespace(run_with_interventions=run)
    res = l21.batched_kl_typed(runner, conv, list(base_patches.values()))
    rows = l21._kl_rows("into_base", 0, list(base_patches), res)
    assert len(rows) == len(base_patches)
    assert rows[0]["kl"] == pytest.approx(0.0)
    assert set(rows[0]["kl_by_type"]) == {"im_start_pos0", "role"}


def test_verified_layer_poles_picks_newest_verified(tmp_path):
    import json

    unit = tmp_path / "experiments" / "M" / "L21" / "N5-positive"
    unit.mkdir(parents=True)
    base_rec = {
        "submission": {
            "identifier": {"kind": "mlp_neuron_pole", "neuron_idx": 5, "pole": "positive"}
        }
    }
    (unit / "20261101T000000Z.json").write_text(
        json.dumps(base_rec | {"verdict": {"status": "REJECTED"}})
    )
    (unit / "20261102T000000Z.json").write_text(
        json.dumps(base_rec | {"verdict": {"status": "VERIFIED"}})
    )
    other = tmp_path / "experiments" / "M" / "L21" / "N6-negative"
    other.mkdir(parents=True)
    other_rec = {
        "submission": {
            "identifier": {"kind": "mlp_neuron_pole", "neuron_idx": 6, "pole": "negative"}
        },
        "verdict": {"status": "REJECTED"},
    }
    (other / "20261102T000000Z.json").write_text(json.dumps(other_rec))
    assert l21.verified_layer_poles(tmp_path, "M", 21) == [(5, "positive")]
