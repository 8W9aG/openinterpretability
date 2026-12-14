"""Tests for Pythia-70m per-head attention scores, sink tests and causal sweeps (#8707)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


stats = _load_script("pythia_attention_sinks_stats")
sinks = _load_script("pythia_attention_sinks")


class _ToyAttn(nn.Module):
    def __init__(self, hidden: int = 8, n_heads: int = 2, layer_idx: int = 0):
        super().__init__()
        self.config = types.SimpleNamespace(num_attention_heads=n_heads)
        self.n_heads = n_heads
        self.head_size = hidden // n_heads
        self.layer_idx = layer_idx
        self.attention_type = "full_attention"
        self.query_key_value = nn.Linear(hidden, 3 * hidden)
        self.dense = nn.Linear(hidden, hidden)

    def forward(self, h: torch.Tensor, layer_past=None):
        if layer_past is not None:
            layer_past.append(h.dtype)
        b, t, _ = h.shape
        qkv = self.query_key_value(h).view(b, t, self.n_heads, 3 * self.head_size).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_size)
        return self.dense(out), None


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int = 8, n_heads: int = 2, layer_idx: int = 0):
        super().__init__()
        self.attention = _ToyAttn(hidden, n_heads, layer_idx)
        self.norm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, hidden * 2)
        self.out = nn.Linear(hidden * 2, hidden)

    def forward(self, h: torch.Tensor):
        attn_out, _ = self.attention(h)
        mlp_out = self.out(F.gelu(self.up(self.norm(h))))
        return h + attn_out + mlp_out


class _ToyModel(nn.Module):
    def __init__(self, n_layers: int = 6, hidden: int = 8, n_heads: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            hidden_size=hidden,
            rotary_pct=0.25,
            max_position_embeddings=16,
        )
        self.emb = nn.Embedding(20, hidden)
        self.layers = nn.ModuleList([_ToyLayer(hidden, n_heads, i) for i in range(n_layers)])

    def forward(self, ids: torch.Tensor):
        h = self.emb(ids)
        for layer in self.layers:
            h = layer(h)
        return h


TOY_ARCH = {
    "parallel": True,
    "layers": "layers",
    "mlp_norm": "norm",
    "mlp_out": "out",
    "components": {},
}


class _ToyTokenizer:
    def __init__(self):
        self.vocab = {0: "<pad>", 1: "\n", 2: ".", 3: "a", 4: "bb", 5: "ccc"}
        self.rev = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        if text in self.rev:
            return [self.rev[text]]
        return [self.rev.get(tok, 3 + (len(tok) % 3)) for tok in text.split()] or [3]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab.get(i, f"t{i}") for i in ids)


class _ToyRunner:
    def __init__(self, model: _ToyModel):
        self.model = model
        self.tokenizer = _ToyTokenizer()

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([self.tokenizer.encode(texts[0])], dtype=torch.long)}


def test_qkv_head_stats_splits_rotated_and_unrotated_key_bias():
    n_heads, head_dim, hidden = 2, 4, 8
    weight = torch.zeros(3 * hidden, hidden)
    bias = torch.zeros(3 * hidden)
    w_view = weight.view(n_heads, 3, head_dim, hidden)
    b_view = bias.view(n_heads, 3, head_dim)
    w_view[0, 0, 0, 0] = 3.0
    w_view[0, 0, 1, 0] = 4.0
    b_view[0, 1, 0] = 6.0  # rotated dim
    b_view[0, 1, 1] = 8.0  # unrotated dim
    b_view[1, 1, 2] = 10.0  # unrotated dim for head 1
    out = stats.qkv_head_stats(weight, bias, n_heads=2, rotary_ndims=1)
    assert out[0] == {"q_weight_norm": 5.0, "k_bias_rot_norm": 6.0, "k_bias_unrot_norm": 8.0}
    assert out[1] == {"q_weight_norm": 0.0, "k_bias_rot_norm": 0.0, "k_bias_unrot_norm": 10.0}


def test_head_scores_for_text_handles_negative_bias_offset_and_delimiters():
    # Two heads, 3 tokens, head_dim=4 with rotary_ndims=1.
    # Head 0 has a giant negative unrotated key bias, shifting every key by -1000.
    q = torch.zeros(1, 2, 3, 4)
    k = torch.zeros(1, 2, 3, 4)
    q[0, 0, :, 1] = 10.0
    q[0, 0, 1:, 0] = 1.0
    k[0, 0, :, 1] = -100.0  # constant offset -1000 on every key
    k[0, 0, 0, 0] = -6.0  # lowest score -1006 -> argmax |score|, weight < 0.01
    k[0, 0, 1, 0] = 2.0  # highest score -998 -> active key (delimiter '\n')
    k[0, 0, 2, 0] = 0.0
    # Head 1 peaks positively on position 0.
    q[0, 1, 1, 0] = 5.0
    k[0, 1, 0, 0] = 4.0
    k_bias_unrot = torch.tensor([[-100.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    decode = lambda tid: {10: "first", 11: "\n", 12: "end"}[tid]  # noqa: E731
    rows = stats.head_scores_for_text(
        q,
        k,
        scale=1.0,
        token_ids=[10, 11, 12],
        decode=decode,
        delim_ids={11},
        k_bias_unrot=k_bias_unrot,
        rotary_ndims=1,
    )
    h0, h1 = rows
    assert h0["max_abs"] == pytest.approx(1006.0)
    assert h0["signed_at_max_abs"] == pytest.approx(-1006.0)
    assert h0["k_pos"] == 0 and h0["k_tok"] == "first"
    assert h0["pos_k_pos"] == 1 and h0["pos_k_tok"] == "\n"
    assert h0["active_signed"] == pytest.approx(-1000.0)
    assert h0["peak_row_spread"] == pytest.approx(8.0)
    assert h0["bias_offset_max"] == pytest.approx(1000.0)
    assert h0["remainder_max"] == pytest.approx(6.0)
    assert h0["delim_mean_weight"] is not None and h0["delim_mean_weight"] > 0.5
    assert h1["max_abs"] == pytest.approx(20.0)
    assert h1["k_pos"] == 0 and h1["weight_at_max_abs"] > 0.99


def test_head_scores_for_text_single_token_and_no_delimiters():
    q = torch.ones(1, 1, 1, 2)
    k = torch.ones(1, 1, 1, 2)
    rows = stats.head_scores_for_text(
        q, k, scale=0.5, token_ids=[7], decode=lambda tid: f"t{tid}", delim_ids={99}
    )
    assert len(rows) == 1
    assert rows[0]["pos0_mean_weight"] == 1.0
    assert rows[0]["delim_mean_weight"] is None
    assert "bias_offset_max" not in rows[0]


def test_aggregate_head_rows_combines_texts_and_probe():
    t0 = [
        {
            "max_abs": 10.0,
            "signed_at_max_abs": 10.0,
            "q_pos": 1,
            "k_pos": 0,
            "k_tok": "a",
            "weight_at_max_abs": 0.9,
            "max_pos": 10.0,
            "pos_k_pos": 0,
            "pos_k_tok": "a",
            "weight_at_max_pos": 0.9,
            "min_neg": -1.0,
            "active_max_abs": 10.0,
            "active_signed": 10.0,
            "active_weight": 0.9,
            "active_k_pos": 0,
            "active_k_tok": "a",
            "peak_row_spread": 5.0,
            "pos0_mean_weight": 0.8,
            "delim_mean_weight": None,
            "bias_offset_max": 9.0,
            "remainder_max": 1.0,
        }
    ]
    t1 = [
        {
            "max_abs": 50.0,
            "signed_at_max_abs": -50.0,
            "q_pos": 2,
            "k_pos": 1,
            "k_tok": "\n",
            "weight_at_max_abs": 0.0,
            "max_pos": 2.0,
            "pos_k_pos": 1,
            "pos_k_tok": "\n",
            "weight_at_max_pos": 0.7,
            "min_neg": -50.0,
            "active_max_abs": 48.0,
            "active_signed": -48.0,
            "active_weight": 0.6,
            "active_k_pos": 1,
            "active_k_tok": "\n",
            "peak_row_spread": 7.0,
            "pos0_mean_weight": 0.2,
            "delim_mean_weight": None,
            "bias_offset_max": 49.0,
            "remainder_max": 2.0,
        }
    ]
    qkv = [{"q_weight_norm": 12.0, "k_bias_rot_norm": 1.0, "k_bias_unrot_norm": 100.0}]
    probe = [{"max_abs": 30.0, "signed_at_max_abs": -30.0}]
    out = stats.aggregate_head_rows([t0, t1], layer=4, qkv_stats=qkv, probe_stats=probe)
    assert len(out) == 1
    row = out[0]
    assert row["layer"] == 4 and row["head"] == 0
    assert row["max_abs"] == 50.0 and row["signed_at_max_abs"] == -50.0
    assert row["max_pos"] == 10.0 and row["min_neg"] == -50.0
    assert row["active_signed"] == -48.0
    assert row["pos0_peak_count"] == 1 and row["pos0_mean_weight"] == 0.5
    assert row["delim_mean_weight"] is None
    assert row["bias_offset_max"] == 49.0 and row["remainder_max"] == 2.0
    assert row["probe_max_abs"] == 30.0 and row["probe_signed"] == -30.0


def test_correlations_and_ols_r2_cover_exact_tied_and_degenerate_cases():
    assert stats.pearson_r([1.0], [2.0]) == 0.0
    assert stats.pearson_r([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
    assert stats.pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert stats.pearson_r([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    assert stats.spearman_rho([1.0, 2.0, 2.0, 10.0], [1.0, 5.0, 5.0, 100.0]) == pytest.approx(1.0)
    assert stats.ols_r2([[1.0], [2.0]], [1.0, 2.0]) == {"r2": 0.0, "loo_r2": 0.0}
    assert stats.ols_r2([[1.0], [2.0], [3.0]], [5.0, 5.0, 5.0]) == {"r2": 0.0, "loo_r2": 0.0}
    exact = stats.ols_r2([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0])
    assert exact == {"r2": 1.0, "loo_r2": 1.0}


def test_summarize_prediction_handles_subset_and_all_large_heads():
    # 5 texts, 2 layers, 2 heads: in layer 0, head 0 is large (>=1000) and head 1 is small.
    head_max = torch.tensor(
        [
            [[1000.0, 10.0], [5000.0, 6000.0]],
            [[2000.0, 20.0], [6000.0, 7000.0]],
            [[3000.0, 15.0], [7000.0, 8000.0]],
            [[4000.0, 30.0], [8000.0, 9000.0]],
            [[5000.0, 25.0], [9000.0, 9500.0]],
        ],
        dtype=torch.float64,
    )
    moves = torch.tensor(
        [[0.0, 0.001], [0.0, 0.002], [0.0, 0.003], [0.0, 0.004], [0.0, 0.005]],
        dtype=torch.float64,
    )
    sub = stats.summarize_prediction(head_max, moves, src_layer=0, dst_layer=1)
    assert sub["layer_max"]["r"] == pytest.approx(1.0)
    assert sub["large_heads_ols"]["heads"] == [0]
    assert sub["large_heads_ols"]["r2"] == 1.0
    assert sub["layer_max"]["max_ratio_over_ulp"] > 0.0
    # When all heads exceed the threshold, large_heads_ols equals all_heads_ols.
    all_large = stats.summarize_prediction(head_max, moves, src_layer=1, dst_layer=1)
    assert all_large["large_heads_ols"]["heads"] == [0, 1]
    assert all_large["large_heads_ols"]["r2"] == all_large["all_heads_ols"]["r2"]


def test_head_mixed_attention_splices_only_selected_heads_and_protects_cache():
    torch.manual_seed(0)
    attn = _ToyAttn(hidden=8, n_heads=2, layer_idx=3).eval()
    # Amplify weights so float32 and float64 diverge visibly.
    with torch.no_grad():
        attn.query_key_value.bias.fill_(500.0)
    x = torch.randn(1, 4, 8)
    cache: list[torch.dtype] = []
    mixed_none = sinks.HeadMixedAttention(attn, [])
    out_none, _ = mixed_none(x, layer_past=cache)
    out_f32, _ = attn(x)
    torch.testing.assert_close(out_none, out_f32)
    # Only the float32 pass should touch layer_past; float64 gets layer_past=None.
    assert cache == [torch.float32]
    # Verify per-head splicing: head 0 comes from float64, head 1 stays float32.
    mixed_h0 = sinks.HeadMixedAttention(attn, [0])
    seen_z = []
    handle = attn.dense.register_forward_pre_hook(lambda _m, a: seen_z.append(a[0].clone()))
    try:
        mixed_h0(x)
        attn(x)
    finally:
        handle.remove()
    z_mixed = seen_z[0].view(1, 4, 2, 4)
    z_f32 = seen_z[1].view(1, 4, 2, 4)
    torch.testing.assert_close(z_mixed[:, :, 1, :], z_f32[:, :, 1, :])


def test_heads_in_float64_wraps_and_restores_on_error():
    model = _ToyModel(n_layers=2, hidden=8, n_heads=2).eval()
    orig = model.layers[1].attention
    with (
        pytest.raises(RuntimeError, match="boom"),
        sinks.heads_in_float64(model, "layers", {1: [0]}),
    ):
        assert isinstance(model.layers[1].attention, sinks.HeadMixedAttention)
        raise RuntimeError("boom")
    assert model.layers[1].attention is orig
    delattr(orig, "attention_type")
    wrapped = sinks.HeadMixedAttention(orig, [0])
    assert not hasattr(wrapped, "attention_type")


def test_eval_moves_and_causal_head_sweep_on_toy_model():
    torch.manual_seed(1)
    model = _ToyModel(n_layers=6, hidden=8, n_heads=2).eval()
    m64 = copy.deepcopy(model).double()
    ids = [torch.tensor([[1, 2, 3]]), torch.tensor([[3, 4, 5]])]
    exact = [sinks.run(m64, TOY_ARCH, [t])[0] for t in ids]
    same = sinks.eval_moves_against_exact(m64, exact, TOY_ARCH, ids, (4, 5))
    assert same == {4: 0.0, 5: 0.0}
    rows = sinks.causal_head_sweep(
        model, exact, TOY_ARCH, ids, large_l3_heads=[0], top_l3_head=0, n_heads=2
    )
    configs = [r["config"] for r in rows]
    assert "L3 all 8 in float64" in configs
    assert "L3 all except H0 in float64" in configs
    assert "L3 all + L4 all except H1 in float64" in configs
    assert all(isinstance(r["mlp_l4"], float) and isinstance(r["mlp_l5"], float) for r in rows)
    assert isinstance(model.layers[3].attention, _ToyAttn)


def test_measure_and_main_emit_every_kind_and_respect_no_causal(monkeypatch, tmp_path):
    import openinterpretability.cli as cli

    torch.manual_seed(2)
    model = _ToyModel(n_layers=6, hidden=8, n_heads=2).eval()
    monkeypatch.setitem(sinks.ARCHITECTURES, "toy/pythia", TOY_ARCH)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: _ToyRunner(model))
    monkeypatch.setattr(sinks, "record_texts", lambda _m: ["a \n bb", ". ccc a", "bb . \n"])

    rows = []
    sinks.measure(
        "toy/pythia", ["a \n bb", ". ccc a", "bb . \n"], rows.append, total_record_texts=9
    )
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "meta"
    assert rows[0]["total_record_texts"] == 9
    assert kinds.count("head") == 12
    assert kinds.count("prediction") == 2
    assert kinds.count("causal") > 0

    out = tmp_path / "sinks.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--model", "toy/pythia", "--texts", "2", "--no-causal", "--out", str(out)],
    )
    sinks.main()
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert written[0]["kind"] == "meta" and written[0]["texts"] == 2
    assert "causal" not in {r["kind"] for r in written}
    # Shallow models (<= 3 layers) emit meta and head rows only, skipping L3->L4 and causal.
    shallow = _ToyModel(n_layers=2, hidden=8, n_heads=2).eval()
    monkeypatch.setattr(cli, "_load_runner", lambda *a: _ToyRunner(shallow))
    shallow_rows = []
    sinks.measure("toy/pythia", ["a bb"], shallow_rows.append, run_causal=True)
    assert {r["kind"] for r in shallow_rows} == {"meta", "head"}
