from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import patchscope as ps
from openinterpretability.harness.patching.patchscope import patchscope
from tests.conftest import N_LAYERS, FakeTokenizer, ToyModel

PROMPTS = {"short": "ab{x}c"}


class BlocklessModel(ToyModel):
    """Runs each block's MLP itself, so no block runs as a module."""

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        for block in self.model.layers:
            x = x + block.mlp(x)
        return SimpleNamespace(logits=self.lm_head(x))


def test_a_block_that_never_runs_as_a_module_is_not_supported():
    torch.manual_seed(0)
    runner = NeuronHookRunner(BlocklessModel().eval(), FakeTokenizer())
    direction = runner.neuron_output_direction(1, 3)
    with pytest.raises(ArchitectureNotSupportedError, match="layer 1's block never ran"):
        patchscope(runner, 1, direction, prompts=PROMPTS)


def test_every_row_stops_at_the_end_of_text_token(toy_model):
    with torch.no_grad():
        toy_model.lm_head.weight.zero_()  # every logit is 0, so greedy picks token 0
    tokenizer = FakeTokenizer()
    tokenizer.eos_token_id = 0
    runner = NeuronHookRunner(toy_model, tokenizer)
    direction = runner.neuron_output_direction(N_LAYERS - 1, 3)
    readout = patchscope(runner, N_LAYERS - 1, direction, prompts=PROMPTS, max_new_tokens=5)
    assert len(readout.readings) == 3  # one layer, three scales
    assert all(r.text == "" and r.control_text == "" for r in readout.readings)


def test_a_patchscope_needs_a_tokenizer(toy_model):
    with pytest.raises(ValueError) as exc:
        patchscope(NeuronHookRunner(toy_model), 1, torch.ones(8))
    assert str(exc.value) == "a Patchscope needs a tokenizer"


def test_block_output_prompt_ids_seed_and_control_indexing(toy_model, monkeypatch):
    t0, t1 = torch.ones(2), torch.zeros(2)
    assert ps._block_output((t0, t1)) is t0
    assert ps._block_output(t0) is t0

    class SpyTokenizer(FakeTokenizer):
        def __init__(self):
            self.calls = []

        def encode(self, text, **kwargs):
            self.calls.append((text, kwargs))
            return super().encode(text)

    tok = SpyTokenizer()
    runner = NeuronHookRunner(toy_model, tok)
    ids, pos = ps._prompt_ids(runner, "ab{x}cd", "?")
    assert pos == 2 and len(ids) == 5
    assert tok.calls == [
        ("?", {"add_special_tokens": False}),
        ("ab", {"add_special_tokens": True}),
        ("cd", {"add_special_tokens": False}),
    ]

    tok.calls.clear()
    ids0, pos0 = ps._prompt_ids(runner, "{x}cd", "?")
    assert pos0 == 0 and len(ids0) == 3
    assert tok.calls == [
        ("?", {"add_special_tokens": False}),
        ("cd", {"add_special_tokens": False}),
    ]

    seen_vectors = []

    def fake_continue(runner_, ids_, pos_, target, vectors, max_new_tokens):
        seen_vectors.append(vectors)
        return ["u0", "u1", "c0", "c1"]

    monkeypatch.setattr(ps, "_continue", fake_continue)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    readout = patchscope(
        runner,
        0,
        direction,
        prompts={"p": "ab{x}c"},
        scales=(1.0, 2.0),
        early_layer=0,
        control_seed=7,
    )
    assert [r.control_text for r in readout.readings] == ["c0", "c1"]
    gen = torch.Generator().manual_seed(7)
    want_ctrl = torch.randn(direction.shape, generator=gen)
    want_ctrl = want_ctrl / want_ctrl.norm()
    got_ctrl = seen_vectors[0][2] / seen_vectors[0][2].norm()
    torch.testing.assert_close(got_ctrl, want_ctrl)
