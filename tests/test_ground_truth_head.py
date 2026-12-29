"""The head plant behind docs/analyses/ground-truth-calibration.md (issue #9081)."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from ground_truth_head import (  # noqa: E402
    HEAD_DIM,
    fit_head,
    head_slices,
    probe_inputs,
    set_head,
)
from ground_truth_helpers import install  # noqa: E402


class Holder:
    """The part of a runner that ``install`` uses: ``model`` and ``mlp``."""

    def __init__(self, model):
        self.model = model

    def mlp(self, layer):
        return self.model.transformer.h[layer].mlp


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = GPT2Config(n_layer=3, n_head=2, n_embd=2 * HEAD_DIM, vocab_size=20, n_positions=32)
    return GPT2LMHeadModel(config).eval()


def test_set_head_changes_only_its_own_slices(model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    state = head_slices(model, 1, 1)
    set_head(model, 1, 1, {k: v + 1 for k, v in state.items()})
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    assert sorted(changed) == [
        "transformer.h.1.attn.c_attn.bias",
        "transformer.h.1.attn.c_attn.weight",
        "transformer.h.1.attn.c_proj.weight",
    ]
    attn = model.transformer.h[1].attn
    assert torch.equal(
        attn.c_proj.weight[:HEAD_DIM], before["transformer.h.1.attn.c_proj.weight"][:HEAD_DIM]
    )
    assert torch.equal(
        head_slices(model, 1, 0)["qkv_w"],
        before["transformer.h.1.attn.c_attn.weight"][
            :,
            list(range(HEAD_DIM))
            + list(range(128, 128 + HEAD_DIM))
            + list(range(256, 256 + HEAD_DIM)),
        ],
    )


def test_probe_inputs_leave_out_the_first_token(model):
    x = probe_inputs(model, [1, 2, 3, 4], 1)
    assert x.shape == (3, 2 * HEAD_DIM)
    assert not x.requires_grad


def test_fit_head_reads_a_context_rule_and_restores_the_model(model):
    # The rule: a token after an earlier marker (19). One head can copy that context.
    docs = [[(d + i * 5) % 6 for i in range(10)] for d in range(8)]
    for d, ids in enumerate(docs):
        ids[2 + d % 3] = 19
    labels = torch.cat([torch.tensor([19 in ids[:i] for i in range(1, len(ids))]) for ids in docs])
    fit = torch.cat([torch.full((len(ids) - 1,), d % 2 == 0) for d, ids in enumerate(docs)])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fitted, w, b = fit_head(model, docs, labels, fit, layer=0, head=0, epochs=30, lr=1e-2)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    set_head(model, 0, 0, fitted)
    x = torch.cat([probe_inputs(model, ids, 1) for ids in docs])
    z = x @ w + b
    assert z[labels & fit].mean() > z[~labels & fit].mean()


def test_install_writes_the_head_of_a_plant(model):
    state = {k: v + 1 for k, v in head_slices(model, 0, 1).items()}
    plant = {"rule": "r", "layer": 1, "neuron": 3, "head": {"layer": 0, "index": 1}}
    weights = {"r": (torch.ones(2 * HEAD_DIM), torch.tensor(0.5)), "r:head": state}
    install(Holder(model), [plant], weights)
    assert torch.equal(head_slices(model, 0, 1)["o_w"], state["o_w"])
    assert model.transformer.h[1].mlp.c_fc.bias[3] == 0.5


def test_install_without_a_head_leaves_attention_alone(model):
    before = model.transformer.h[0].attn.c_proj.weight.clone()
    plant = {"rule": "r", "layer": 1, "neuron": 3}
    install(Holder(model), [plant], {"r": (torch.ones(2 * HEAD_DIM), torch.tensor(0.5))})
    assert torch.equal(model.transformer.h[0].attn.c_proj.weight, before)
