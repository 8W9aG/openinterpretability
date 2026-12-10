"""Tests for the Qwen2.5 per-head attention scores and bias parts (#9648)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


stats = _load_script("qwen_attention_sinks_stats")
sinks = _load_script("qwen_attention_sinks")


def _rope(t: int, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    freqs = torch.arange(t, dtype=torch.float64)[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def test_expand_kv_repeats_each_key_head_for_its_query_group():
    k = torch.arange(2, dtype=torch.float64).view(1, 2, 1, 1).expand(1, 2, 3, 4)
    out = stats.expand_kv(k, 6)
    assert out.shape == (1, 6, 3, 4)
    assert out[0, :, 0, 0].tolist() == [0, 0, 0, 1, 1, 1]


def test_expand_kv_rejects_a_head_count_that_is_not_a_multiple():
    with pytest.raises(ValueError, match="not a multiple"):
        stats.expand_kv(torch.zeros(1, 2, 3, 4), 5)


def test_rotate_is_identity_at_position_zero_and_keeps_the_norm():
    cos, sin = _rope(5, 8)
    x = torch.randn(2, 5, 8, dtype=torch.float64)
    r = stats.rotate(x, cos, sin)
    assert torch.allclose(r[:, 0], x[:, 0])
    assert torch.allclose(r.norm(dim=-1), x.norm(dim=-1))
    assert not torch.allclose(r[:, 1], x[:, 1])


def test_score_terms_add_up_to_the_rotated_score():
    torch.manual_seed(0)
    h, t, d = 2, 5, 8
    cos, sin = _rope(t, d)
    # Use float64 inputs. A float32 sum ``qi + qb`` rounds, and its error depends on the
    # platform: this test failed on macOS CI. score_terms adds in float64.
    f64 = torch.float64
    qi, ki = torch.randn(h, t, d, dtype=f64), torch.randn(h, t, d, dtype=f64)
    qb, kb = torch.randn(h, d, dtype=f64), torch.randn(h, d, dtype=f64)
    terms = stats.score_terms(qi, qb, ki, kb, cos, sin, 0.5)
    assert set(terms) == set(stats.TERMS)
    q = stats.rotate(qi + qb[:, None], cos, sin)
    k = stats.rotate(ki + kb[:, None], cos, sin)
    assert torch.allclose(sum(terms.values()), (q @ k.transpose(-2, -1)) * 0.5)
    # The bias-bias part on the diagonal is b_q · b_k: RoPE cancels at distance 0.
    diag = terms["bias_bias"].diagonal(dim1=-2, dim2=-1)
    assert torch.allclose(diag, ((qb * kb).sum(-1).double() * 0.5)[:, None].expand(h, t))


def _peak_rows(q_pos: int, k_pos: int, max_abs: float = 1.0) -> list[dict]:
    return [{"q_pos": q_pos, "k_pos": k_pos, "max_abs": max_abs}]


def test_bias_fields_reads_the_parts_at_the_peak_and_the_offset_row():
    t = 3
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    terms = {n: torch.zeros(1, t, t, dtype=torch.float64) for n in stats.TERMS}
    terms["bias_bias"][0] = torch.tensor([[5.0, 0, 0], [6.0, 7.0, 0], [8.0, 9.0, 100.0]])
    terms["input_bias"][0, 2, 0] = -2.0
    terms["input_input"][0] = torch.tensor([[1.0, 0, 0], [0, -3.0, 0], [0, 4.0, 0]])
    terms["bias_input"][0, 0, 1] = 1000.0  # Above the diagonal: masked out.
    rows = _peak_rows(2, 1)
    stats.bias_fields(terms, rows, mask)
    row = rows[0]
    assert row["bias_bias_at_peak"] == 9.0
    assert row["input_input_at_peak"] == 4.0
    assert row["input_bias_at_peak"] == 0.0
    assert row["bias_offset_max"] == 100.0
    # The remainder ignores the masked 1000 above the diagonal.
    assert row["remainder_max"] == 4.0
    # The offset row 2 is [6, 9, 100] after the -2 on key 0.
    assert row["offset_row_spread"] == 94.0
    assert row["self_peak"] is False
    rows = _peak_rows(1, 1)
    stats.bias_fields(terms, rows, mask)
    assert rows[0]["self_peak"] is True


def test_aggregate_bias_fields_takes_the_parts_from_the_largest_peak():
    def item(max_abs, val, spread, self_peak):
        return {
            "max_abs": max_abs,
            **{f"{n}_at_peak": val for n in stats.TERMS},
            "offset_row_spread": spread,
            "self_peak": self_peak,
        }

    out = stats.aggregate_bias_fields(
        [item(1.0, 1.0, 3.0, True), item(9.0, 2.0, 1.0, False), item(4.0, 3.0, 2.0, True)]
    )
    assert out["bias_bias_at_peak"] == 2.0
    assert out["input_input_at_peak"] == 2.0
    assert out["offset_row_spread_at_peak"] == 1.0
    assert out["offset_row_spread_median"] == 2.0
    assert out["self_peak_count"] == 2


def test_weight_stats_pairs_each_query_head_with_its_key_head():
    d, hidden = 2, 3
    qw = torch.ones(4 * d, hidden)
    qb = torch.tensor([1.0, 0, 0, 1, 2, 0, 0, 2])
    kw = torch.ones(2 * d, hidden) * 2
    kb = torch.tensor([3.0, 0, 0, 4])
    out = stats.weight_stats(qw, qb, kw, kb, 4, 2)
    assert [r["kv_head"] for r in out] == [0, 0, 1, 1]
    assert out[0]["q_bias_norm"] == 1.0
    assert out[0]["k_bias_norm"] == 3.0
    assert out[2]["k_bias_norm"] == 4.0
    assert out[0]["bias_dot"] == 3.0
    assert out[1]["bias_dot"] == 0.0
    assert out[3]["bias_dot"] == 8.0
    assert out[0]["q_weight_norm"] == pytest.approx(6**0.5, abs=1e-3)
    assert out[0]["k_weight_norm"] == pytest.approx(24**0.5, abs=1e-3)


def test_key_bias_spectrum_counts_the_pairs_that_barely_turn():
    inv_freq = torch.tensor([1.0, 0.1, 0.001, 0.00001], dtype=torch.float64)
    # Key head 0: pair 0 holds 9 and the slowest pair holds 16 of the squared norm 25.
    # Key head 1: everything in pair 1, which turns 10 rad over 100 tokens.
    k_bias = torch.tensor([3.0, 0, 0, 0, 0, 0, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0])
    out = stats.key_bias_spectrum(k_bias, inv_freq, 2, 100, 0.1)
    # Over 100 tokens, pairs 2 and 3 turn by 0.1 and 0.001 rad: only pair 3 is below 0.1.
    assert out[0] == {
        "kv_head": 0,
        "k_bias_norm": 5.0,
        "slow_pairs": 1,
        "slow_share": 0.64,
        "slowest_pair_share": 0.64,
    }
    assert out[1]["slow_share"] == 0.0
    assert out[1]["k_bias_norm"] == 2.0
    assert stats.key_bias_spectrum(k_bias, inv_freq, 2, 10, 0.1)[0]["slow_pairs"] == 2


class _Tok:
    """A tiny tokenizer: one ID per character, with ``\\n`` and ``.`` as delimiters."""

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([self.encode(text)])}

    def encode(self, text):
        return [ord(c) % 60 for c in text][:24] or [1]

    def decode(self, ids):
        return "".join(chr(i + 32) for i in ids)


@pytest.fixture(scope="module")
def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg).double().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.bias.normal_(0, 3.0)
            layer.self_attn.k_proj.bias.normal_(0, 3.0)
    return model


def test_measure_on_a_tiny_qwen2_decomposes_every_score_exactly(tiny_qwen):
    rows: list[dict] = []
    real = F.scaled_dot_product_attention
    sinks.measure(tiny_qwen, _Tok(), ["hello world.", "a\nb c d"], rows.append, "tiny")
    assert F.scaled_dot_product_attention is real
    for layer in tiny_qwen.model.layers:
        attn = layer.self_attn
        assert not attn._forward_pre_hooks and not attn.q_proj._forward_hooks
    meta = rows[0]
    heads = [r for r in rows if r["kind"] == "head"]
    spectra = [r for r in rows if r["kind"] == "key_bias"]
    assert [(r["layer"], r["kv_head"]) for r in spectra] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(r["tokens"] == 12 and 0 <= r["slow_share"] <= 1 for r in spectra)
    assert meta["kind"] == "meta" and meta["n_kv_heads"] == 2 and meta["texts"] == 2
    assert meta["tokens"] == [12, 7]
    assert len(heads) == 2 * 4
    assert [(r["layer"], r["head"]) for r in heads] == [(i, h) for i in range(2) for h in range(4)]
    for r in heads:
        assert r["model"] == "tiny"
        assert r["decomposition_error"] < 1e-9
        parts = sum(r[f"{n}_at_peak"] for n in stats.TERMS)
        assert parts == pytest.approx(r["signed_at_max_abs"], abs=1e-2)
        assert r["max_abs"] <= r["bias_offset_max"] + r["remainder_max"] + 1e-6
        assert r["kv_head"] == r["head"] // 2
        assert 0 <= r["self_peak_count"] <= 2
        assert 0 <= r["probe_k_pos"] <= r["probe_q_pos"]
        json.dumps(r)


def test_model_dtype_is_float64_on_the_cpu_only():
    assert sinks.model_dtype("cpu") is torch.float64
    assert sinks.model_dtype("cuda") is torch.float32
    assert sinks.model_dtype("cuda:1") is torch.float32


def test_measure_reads_float32_model_scores_in_float64(tiny_qwen):
    import copy

    rows64: list[dict] = []
    rows32: list[dict] = []
    sinks.measure(tiny_qwen, _Tok(), ["hello world."], rows64.append, "tiny")
    sinks.measure(copy.deepcopy(tiny_qwen).float(), _Tok(), ["hello world."], rows32.append)
    assert rows32[0]["model"] == sinks.MODEL_NAME
    for a, b in zip(rows64[1:9], rows32[1:9], strict=True):
        assert b["max_abs"] == pytest.approx(a["max_abs"], rel=1e-4)
        assert b["decomposition_error"] < 1e-3


def test_main_writes_jsonl(tmp_path, monkeypatch, tiny_qwen):
    import transformers

    monkeypatch.setattr(sinks, "record_texts", lambda name: ["x.", "y z", "w"])
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: tiny_qwen
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    threads: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    out = tmp_path / "rows.jsonl"
    argv = ["qwen_attention_sinks", "--texts", "2", "--out", str(out), "--threads", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    sinks.main()
    assert threads == [3]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["kind"] == "meta"
    assert rows[0]["texts"] == 2 and rows[0]["total_record_texts"] == 3
    assert len(rows) == 1 + 2 * 4 + 2 * 2
