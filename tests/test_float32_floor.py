"""Each layer's float32 floor from its attention scores (harness/float32_floor.py, #8595)."""

import pytest
import torch
from torch.nn import functional as F

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.runtime import float32_floor as ff


def test_score_sizes_records_the_causal_scores_by_layer_and_restores():
    real = F.scaled_dot_product_attention
    q = torch.tensor([[[[100.0], [1.0]]]])  # [batch, head, tokens, dim]
    k = torch.tensor([[[[1.0], [3.0]]]])
    with ff.score_sizes(2) as sizes:
        F.scaled_dot_product_attention(q, k, q, is_causal=True)
        F.scaled_dot_product_attention(q, k, q, scale=0.5, is_causal=True)
        F.scaled_dot_product_attention(q * 2, k, q, scale=1.0, is_causal=True)  # layer 0 again
    assert F.scaled_dot_product_attention is real
    # Token 0 sees key 0 only, so its score 100 × 3 with key 1 is not used.
    assert sizes == [pytest.approx(200.0), pytest.approx(50.0)]
    assert sizes.calls == 3


def test_score_sizes_puts_the_real_function_back_after_an_error():
    real = F.scaled_dot_product_attention
    with pytest.raises(RuntimeError), ff.score_sizes(1):
        raise RuntimeError("stop")
    assert F.scaled_dot_product_attention is real


def test_score_sizes_repeats_each_key_head_for_its_query_group():
    # Two query heads share one key head (grouped-query attention, ``enable_gqa``).
    q = torch.tensor([[[[2.0]], [[-7.0]]]])  # [batch, 2 heads, 1 token, dim]
    k = torch.tensor([[[[3.0]]]])  # [batch, 1 head, 1 token, dim]
    with ff.score_sizes(1) as sizes:
        out = F.scaled_dot_product_attention(q, k, k, scale=1.0, enable_gqa=True)
    assert sizes == [pytest.approx(21.0)]
    assert out.shape == q.shape  # the real function still ran


def test_score_sizes_scales_by_one_over_root_d_by_default():
    q = torch.tensor([[[[4.0, 0.0, 0.0, 0.0]]]])
    with ff.score_sizes(1) as sizes:
        F.scaled_dot_product_attention(q, q, q)
    assert sizes == [pytest.approx(16.0 / 2.0)]


def test_scores_seen_includes_the_own_layer_only_for_a_sequential_block():
    sizes = [5.0, 100.0, 2.0]
    assert ff.scores_seen(sizes, parallel=False) == [5.0, 100.0, 100.0]
    assert ff.scores_seen(sizes, parallel=True) == [0.0, 5.0, 100.0]
    assert ff.scores_seen([], parallel=True) == []


class _Tokenizer:
    """Encodes any text as the same few token ids."""

    pad_token = "<pad>"

    def __call__(self, texts, return_tensors=None, padding=None):
        return {"input_ids": torch.tensor([[1, 5, 2, 7, 3]] * len(texts))}


def _gpt2(attn: str = "sdpa"):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=16, vocab_size=10)
    config._attn_implementation = attn
    return GPT2LMHeadModel(config).eval()


def _scores(model, parallel: bool) -> list[float]:
    """Each layer's largest causal score, computed by hand from the model's own pass."""
    with ff.score_sizes(len(model.transformer.h)) as sizes, torch.no_grad():
        model(torch.tensor([[1, 5, 2, 7, 3]]))
    return ff.scores_seen(sizes, parallel)


def test_float32_floors_scale_the_scores_seen_and_are_measured_once(monkeypatch):
    model = _gpt2()
    runner = NeuronHookRunner(model, _Tokenizer())
    monkeypatch.setattr(ff, "_FLOORS", ff.weakref.WeakKeyDictionary())
    floors = ff.float32_floors(runner)
    expected = [ff.FLOOR_FACTOR * s * ff.FLOAT32_STEP for s in _scores(model, parallel=False)]
    assert floors == pytest.approx(expected) and len(floors) == 2
    assert floors[1] >= floors[0] > 0  # sequential: layer 1 sees layer 0's scores too
    # A second runner of the same model doesn't run it again.
    monkeypatch.setattr(model, "forward", lambda **_: pytest.fail("ran again"))
    assert ff.float32_floors(NeuronHookRunner(model, _Tokenizer())) is floors


def test_float32_floors_of_a_parallel_block_skip_its_own_layer(monkeypatch):
    model = _gpt2()
    model.config.use_parallel_residual = True  # as GPT-NeoX (Pythia) says it
    monkeypatch.setattr(ff, "_FLOORS", ff.weakref.WeakKeyDictionary())
    floors = ff.float32_floors(NeuronHookRunner(model, _Tokenizer()))
    assert floors[0] == 0.0
    assert floors[1] == pytest.approx(ff.FLOOR_FACTOR * _scores(model, True)[1] * ff.FLOAT32_STEP)


def test_float32_floors_need_sdpa_attention(monkeypatch):
    monkeypatch.setattr(ff, "_FLOORS", ff.weakref.WeakKeyDictionary())
    with pytest.raises(
        ArchitectureNotSupportedError, match="through SDPA, and the model made no SDPA call"
    ):
        ff.float32_floors(NeuronHookRunner(_gpt2("eager"), _Tokenizer()))


def test_a_model_without_heads_has_no_floor(toy_runner):
    assert ff.float32_floors(toy_runner) == [0.0] * len(toy_runner.layers)


def test_unit_floors_are_for_neuron_poles_only(monkeypatch, toy_runner):
    from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier

    monkeypatch.setattr(ff, "float32_floors", lambda runner: [0.5] * len(runner.layers))
    neuron = NeuronIdentifier(model_name="toy", layer=0, neuron_idx=1, pole="positive")
    head = HeadIdentifier(model_name="toy", layer=0, head_idx=1)
    assert ff.unit_floors(neuron, toy_runner) == [0.5] * len(toy_runner.layers)
    assert ff.unit_floors(head, toy_runner) == []
