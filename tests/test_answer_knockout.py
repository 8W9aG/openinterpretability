"""Attention-edge knockout (#5059): the mask edit, the windows and ``answers knockout``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_answers
from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.knockout import measure as ak
from openinterpretability.knockout.mask import attention_module, blocked_mask, edge_knockout
from tests.conftest import FakeTokenizer
from tests.test_answer_records import _claim

IDS = torch.tensor([[3, 1, 4, 1, 5, 9]])


def _qwen(attn: str):
    """A tiny Qwen2 from config, with the same weights for each attention backend."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                         num_attention_heads=2, num_key_value_heads=1, vocab_size=16,
                         attn_implementation=attn)  # fmt: skip
    return NeuronHookRunner(Qwen2ForCausalLM(config).double().eval())


@torch.no_grad()
def _logits(runner, **kw):
    return runner.model(input_ids=IDS, **kw).logits[0]


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_no_keys_or_no_layers_leave_the_logits_unchanged(attn):
    runner = _qwen(attn)
    clean = _logits(runner)
    with edge_knockout(runner, [0, 1], -1, []):
        assert torch.equal(_logits(runner), clean)
    with edge_knockout(runner, [], -1, [0, 1]):
        assert torch.equal(_logits(runner), clean)


def test_eager_and_sdpa_give_the_same_knockout():
    eager, sdpa = _qwen("eager"), _qwen("sdpa")
    with edge_knockout(eager, [0, 1], -1, [0, 2]):
        a = _logits(eager)
    with edge_knockout(sdpa, [0, 1], -1, [0, 2]):
        b = _logits(sdpa)
    assert torch.allclose(a, b, atol=1e-10)
    assert not torch.allclose(a[-1], _logits(eager)[-1])  # the block changed the answer
    assert torch.allclose(a[:-1], _logits(eager)[:-1])  # and nothing at other positions


def test_a_padded_batch_mask_is_blocked_too():
    runner = _qwen("sdpa")
    mask = torch.ones_like(IDS)
    clean = _logits(runner)
    with edge_knockout(runner, [0], -1, [1]):
        blocked = _logits(runner, attention_mask=mask)
    assert not torch.allclose(blocked[-1], clean[-1])


def test_only_the_query_row_of_the_blocked_layer_changes():
    runner = _qwen("eager")
    clean = runner.model(input_ids=IDS, output_attentions=True).attentions
    with edge_knockout(runner, [1], 5, [1, 3]):
        out = runner.model(input_ids=IDS, output_attentions=True).attentions
    assert torch.equal(out[0], clean[0])  # layer 0 is not in the window
    assert torch.equal(out[1][..., :5, :], clean[1][..., :5, :])
    row = out[1][0, :, 5]
    assert torch.all(row[:, [1, 3]] == 0)
    assert torch.allclose(row.sum(-1), torch.ones(2, dtype=row.dtype))
    kept = clean[1][0, :, 5][:, [0, 2, 4, 5]]
    assert torch.allclose(row[:, [0, 2, 4, 5]], kept / kept.sum(-1, keepdim=True))


def test_the_hooks_come_off_after_the_block_and_after_an_error():
    runner = _qwen("eager")
    module = attention_module(runner, 0)
    with pytest.raises(RuntimeError), edge_knockout(runner, [0], -1, [0]):
        assert len(module._forward_pre_hooks) == 1
        raise RuntimeError
    assert not module._forward_pre_hooks


def test_attention_module_is_the_parent_of_the_output_projection(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2)
    assert attention_module(runner, 1) is tiny_gpt2.transformer.h[1].attn


def test_flash_attention_is_refused():
    runner = _qwen("eager")
    runner.model.config._attn_implementation = "flash_attention_2"
    refused = pytest.raises(ArchitectureNotSupportedError, match="dense attention mask")
    with refused, edge_knockout(runner, [0], -1, [0]):
        pass


def test_blocked_mask_copies_a_float_mask_and_keeps_its_dtype():
    mask = torch.zeros(1, 1, 3, 3, dtype=torch.float16)
    out = blocked_mask(mask, 3, 2, [0, 1], torch.zeros(1))
    assert out.dtype == torch.float16 and torch.all(mask == 0)
    assert out[0, 0, 2].tolist() == [torch.finfo(torch.float16).min] * 2 + [0.0]
    assert torch.all(out[0, 0, :2] == 0)


def test_blocked_mask_builds_the_causal_mask_in_the_hidden_dtype():
    out = blocked_mask(None, 2, 0, [], torch.zeros(1, dtype=torch.float64))
    low = torch.finfo(torch.float64).min
    assert out.dtype == torch.float64 and out.shape == (1, 1, 2, 2)
    assert out[0, 0].tolist() == [[0.0, low], [0.0, 0.0]]


def test_cut_and_scan_agree_with_each_window(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2.double(), FakeTokenizer())
    cuts = ak.scan(runner, "abcd", 7, -1, [0, 1], window=1)
    assert len(cuts) == 2
    assert cuts == [ak.knockout_cut(runner, "abcd", 7, -1, [0, 1], [i]) for i in range(2)]
    assert any(abs(c) > 1e-6 for c in cuts)
    assert ak.knockout_cut(runner, "abcd", 7, -1, [], [0, 1]) == 0.0
    assert ak.knockout_cut(runner, "abcd", 7, -1, [0], [0], clean=1.0) != cuts[0]


def test_source_positions_refuses_a_missing_token():
    runner = SimpleNamespace(encode=lambda p: {"input_ids": torch.tensor([[1, 2]])},
                             tokenizer=SimpleNamespace(decode=lambda ids: "x"))  # fmt: skip
    with pytest.raises(ValueError, match="' y'"):
        ak.source_positions(runner, "xx", " y")


def test_windows_centre_on_each_layer_and_refuse_zero():
    assert [(w.start, w.stop) for w in ak.windows(3, 1)] == [(0, 1), (1, 2), (2, 3)]
    # An even window puts its extra layer after the centre.
    assert [(w.start, w.stop) for w in ak.windows(5, 2)] == [(0, 2), (1, 3), (2, 4), (3, 5),
                                                             (4, 5)]  # fmt: skip
    with pytest.raises(ValueError, match="at least one layer"):
        ak.windows(3, 0)


@pytest.fixture
def runner(tiny_gpt2, monkeypatch):
    gpt2 = NeuronHookRunner(tiny_gpt2.double(), FakeTokenizer())
    monkeypatch.setattr(cli_answers, "_load_runner", lambda *a, **k: gpt2)
    return gpt2


def _cli(*args):
    return CliRunner().invoke(cli, ["answers", "knockout", *map(str, args)])


def test_the_command_prints_a_cut_for_each_window_and_the_largest(runner):
    # FakeTokenizer decodes the id of "b" as "i".
    result = _cli("--model", "m", "--prompt", "abcd", "--answer", "e", "--source", "i",
                  "--window", "1")  # fmt: skip
    assert result.exit_code == 0, result.output
    line = result.output.strip().splitlines()[-1]
    assert line.startswith("'i' at [1]: L0:") and " L1:" in line and "(largest: L" in line
    cuts = ak.scan(runner, "abcd", runner.tokenizer.encode("e")[0], -1, [1], 1)
    top = max(range(2), key=lambda i: cuts[i])
    assert line.endswith(f"(largest: L{top}, {cuts[top]:+.3f})")


def test_the_command_reads_a_claim_and_its_sources(runner, tmp_path):
    path = tmp_path / "claim.json"
    path.write_text(_claim(sources=["b"]).model_dump_json())
    result = _cli("--claim", path)  # "b" decodes as "i", so the claim's source is missing
    assert result.exit_code == 2 and "no token of the prompt is 'b'" in result.output
    result = _cli("--claim", path, "--source", "i", "--position", "2")
    assert result.exit_code == 0 and result.output.count("'i' at [1]") == 1


@pytest.mark.parametrize(("args", "message"), [
    ((), "pass --claim"),
    (("--model", "m", "--prompt", "ab", "--answer", "e", "--source", "i", "--window", "0"),
     "at least one layer"),
    (("--model", "m", "--prompt", "ab", "--answer", "ee", "--source", "i"), "not one"),
])  # fmt: skip
def test_the_command_refuses_missing_or_bad_values(runner, args, message):
    result = _cli(*args)
    assert result.exit_code == 2 and message in result.output


def test_the_hook_edits_the_mask_the_layer_gets_and_reads_positional_hidden_states():
    from openinterpretability.knockout.mask import _hook

    given = torch.zeros(1, 1, 3, 3)
    given[..., 0, 1] = -5.0  # a mask the model built, which the hook must keep
    _, kwargs = _hook(-1, [0])(None, (), {"hidden_states": torch.zeros(1, 3, 4),
                                          "attention_mask": given})  # fmt: skip
    assert torch.equal(kwargs["attention_mask"], blocked_mask(given, 3, -1, [0], given))
    args, kwargs = _hook(1, [0])(None, (torch.zeros(1, 2, 4),), {"attention_mask": None})
    assert args[0].shape == (1, 2, 4) and kwargs["attention_mask"].shape == (1, 1, 2, 2)


def test_attention_module_strips_only_the_last_part_of_a_deep_path():
    from torch import nn

    attn = nn.ModuleDict({"o_proj": nn.Linear(4, 4)})
    layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
                           "block": nn.ModuleDict({"attn": attn})})  # fmt: skip
    model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
    runner = NeuronHookRunner(model, attn_out_path="block.attn.o_proj")
    assert attention_module(runner, 0) is attn


def test_a_new_causal_mask_is_on_the_hidden_device():
    out = blocked_mask(None, 3, -1, [0], torch.zeros(1, device="meta"))
    assert out.device.type == "meta" and out.shape == (1, 1, 3, 3)


def test_a_bool_mask_gets_false_at_the_blocked_edges():
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool).tril()
    out = blocked_mask(mask, 3, -1, [0, 2], torch.zeros(1))
    assert out.dtype == torch.bool
    assert out[0, 0].tolist() == [[True, False, False], [True, True, False], [False, True, False]]


def test_a_known_clean_value_is_used_and_scan_runs_one_clean_pass(tiny_gpt2, monkeypatch):
    from openinterpretability.explain.explain_coverage import _log_prob

    runner = NeuronHookRunner(tiny_gpt2.double(), FakeTokenizer())
    clean = _log_prob(runner, "abcd", 7, -1)
    cut = ak.knockout_cut(runner, "abcd", 7, -1, [0], [0])
    assert ak.knockout_cut(runner, "abcd", 7, -1, [0], [0], clean=clean + 1.0) == pytest.approx(
        cut + 1.0
    )
    calls = []
    monkeypatch.setattr(ak, "_log_prob", lambda *a: calls.append(a) or _log_prob(*a))
    ak.scan(runner, "abcd", 7, -1, [0], window=1)
    assert len(calls) == runner.n_layers + 1


def test_an_odd_window_has_as_many_layers_before_its_centre_as_after():
    assert [(w.start, w.stop) for w in ak.windows(4, 3)] == [(0, 2), (0, 3), (1, 4), (2, 4)]
