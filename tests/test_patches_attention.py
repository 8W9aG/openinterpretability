"""The reroute op: weaker or cut attention edges (patches/attention.py, #5298)."""

from __future__ import annotations

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.knockout.mask import edge_knockout
from openinterpretability.patches.apply import applied, logits, zero_start_check
from openinterpretability.patches.attention import rerouted
from openinterpretability.patches.schema import Op, PatchError, ref
from tests.test_patches import IDS, neox, tensor_store

__all__ = ["neox", "tensor_store"]  # the fixtures, used by name below

PATTERNS = ["blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern"]


def _op(*targets, gate=None, **params):
    return Op(op_id="r", type="reroute", targets=list(targets or PATTERNS), params=params,
              gate=gate)  # fmt: skip


def _run(model, *ops, strength=1.0, ids=IDS):
    with applied(model, [(ref("p", op.op_id), op) for op in ops], strength):
        return logits(model, ids)


def _patterns(model, *ops, ids=IDS):
    """Each layer's attention weights with ``ops`` applied."""
    model.set_attn_implementation("eager")
    with torch.no_grad(), applied(model, [(ref("p", op.op_id), op) for op in ops]):
        return model(input_ids=ids, output_attentions=True).attentions


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_a_full_reroute_is_the_edge_knockout(neox, attention):
    neox.set_attn_implementation(attention)
    with edge_knockout(NeuronHookRunner(neox), [0, 1], -1, [0, 2]):
        expected = logits(neox, IDS)
    got = _run(neox, _op(keys=[0, 2], queries=[-1]))
    assert torch.allclose(got, expected, atol=1e-5)
    assert not torch.allclose(got, logits(neox, IDS), atol=1e-4)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_a_reroute_at_zero_strength_keeps_the_logits(neox, attention):
    neox.set_attn_implementation(attention)
    assert zero_start_check(neox, [("p:r", _op(keys=[0]))], IDS) < 1e-5


def test_a_part_reroute_scales_the_edges_and_gives_the_rest_to_the_others(neox):
    (base, _), (got, _) = _patterns(neox), _patterns(neox, _op(PATTERNS[0], keys=[1], scale=0.25))
    expected = base.clone()
    expected[..., 1] *= 0.75
    expected /= expected.sum(-1, keepdim=True)
    assert torch.allclose(got, expected, atol=1e-6)
    assert not torch.allclose(got, base, atol=1e-3)


def test_a_reroute_acts_only_on_its_heads_and_queries(neox):
    op = _op(PATTERNS[0], keys=[0], queries=[2, 99], heads=[1])
    (base, _), (got, _) = _patterns(neox), _patterns(neox, op)
    assert got[0, 1, 2, 0] == 0.0 and base[0, 1, 2, 0] > 0.0
    got[0, 1, 2] = base[0, 1, 2]
    assert torch.allclose(got, base, atol=1e-6)


def test_key_tokens_choose_the_keys_of_each_text_in_a_batch(neox):
    ids = torch.tensor([[3, 7, 11, 2], [7, 3, 2, 5]])
    first, _ = _patterns(neox, _op(PATTERNS[0], key_tokens=[7]), ids=ids)
    assert (first[0, :, 2:, 1] == 0).all() and (first[1, :, 1:, 0] == 0).all()
    assert (first[0, :, 2:, 0] > 0).all() and (first[1, :, 2:, 1] > 0).all()


def test_a_query_whose_every_visible_edge_is_chosen_keeps_its_pattern(neox):
    (base, _), (got, _) = _patterns(neox), _patterns(neox, _op(PATTERNS[0], keys=[0, 1]))
    assert torch.allclose(got[:, :, :2], base[:, :, :2], atol=1e-6)
    assert (got[:, :, 2:, :2] == 0).all()


def test_a_gated_reroute_acts_only_at_the_queries_where_the_gate_is_open(neox):
    gate = Op(op_id="g", type="gate", params={"function": {"kind": "token_match", "tokens": [11]}})
    (base, _), (got, _) = _patterns(neox), _patterns(neox, gate, _op(PATTERNS[0], keys=[0],
                                                                     gate="g"))  # fmt: skip
    assert (got[0, :, 2, 0] == 0).all()  # token 11 is at position 2
    others = [0, 1, 3, 4, 5]
    assert torch.allclose(got[:, :, others], base[:, :, others], atol=1e-6)


def test_padding_stays_hidden(neox):
    padded = torch.tensor([[0, 0, 1, 1, 1, 1]])  # on the left, where a causal mask shows it
    neox.set_attn_implementation("eager")
    with torch.no_grad(), applied(neox, [("p:r", _op(PATTERNS[0], keys=[2]))]):
        got = neox(input_ids=IDS, attention_mask=padded, output_attentions=True).attentions[0]
    assert (got[..., 2:, :2] == 0).all() and (got[0, :, 3:, 2] == 0).all()
    assert (got[0, :, 2, 2] == 1).all()  # the first real token reads only itself


def test_a_bool_mask_and_no_mask_give_the_same_result():
    chosen = torch.tensor([True, False, False])[None, None, None].expand(1, 1, 3, 3)
    causal = torch.ones(1, 1, 3, 3, dtype=torch.bool).tril()
    out = [rerouted(m, chosen, torch.tensor(1.0), torch.zeros(1)) for m in (None, causal)]
    assert torch.equal(*out)
    assert out[0].isfinite().all() and out[0].dtype == torch.float32
    assert out[0].softmax(-1)[0, 0].tolist() == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                                 [0.0, 0.5, 0.5]]  # fmt: skip


def test_a_factor_beyond_one_cuts_the_edges_and_one_below_zero_does_nothing():
    chosen = torch.tensor([[False, False], [True, False]])[None, None]
    over, one, under, zero = (rerouted(None, chosen, torch.tensor(f), torch.zeros(1))
                              for f in (2.0, 1.0, -1.0, 0.0))  # fmt: skip
    assert torch.equal(over, one) and torch.equal(under, zero)


@pytest.mark.parametrize(("op", "message"), [
    (_op(), "^reroute op 'r' needs either keys or key_tokens$"),
    (_op(keys=[0], key_tokens=[1]), "^reroute op 'r' needs either keys or key_tokens$"),
    (_op("blocks.0.attn.hook_z", keys=[0]),
     r"^reroute op 'r' targets blocks.<i>.attn.hook_pattern, not \['blocks.0.attn.hook_z'\]$"),
    (Op(op_id="r", type="reroute", params={"keys": [0]}),
     r"^reroute op 'r' targets blocks.<i>.attn.hook_pattern, not \[\]$"),
])  # fmt: skip
def test_a_reroute_that_cannot_be_installed_is_refused(neox, op, message):
    with pytest.raises(PatchError, match=message):
        _run(neox, op)


def test_flash_attention_is_refused(neox, monkeypatch):
    monkeypatch.setattr(neox.config, "_attn_implementation_internal", "flash_attention_2")
    message = "^a reroute op needs a dense attention mask, which flash attention lacks$"
    with pytest.raises(PatchError, match=message):
        _run(neox, _op(keys=[0]))


def test_a_pass_that_continues_a_cache_is_refused(neox):
    with torch.no_grad(), applied(neox, [("p:r", _op(keys=[0]))]):
        first = neox(input_ids=IDS, use_cache=True)  # an empty cache is accepted
        with pytest.raises(PatchError, match="^a reroute op needs every position in one pass: use"):
            neox(input_ids=IDS[:, :1], past_key_values=first.past_key_values)


@pytest.mark.parametrize("kind", ["gpt2", "qwen2"])
def test_the_other_architectures_reroute_too(kind):
    from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = (GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50))
             if kind == "gpt2" else
             Qwen2ForCausalLM(Qwen2Config(num_hidden_layers=2, hidden_size=16, vocab_size=50,
                                          intermediate_size=32, num_attention_heads=2,
                                          num_key_value_heads=2))).eval()  # fmt: skip
    with edge_knockout(NeuronHookRunner(model), [0, 1], -1, [0]):
        expected = logits(model, IDS)
    assert torch.allclose(_run(model, _op(keys=[0], queries=[-1])), expected, atol=1e-5)
