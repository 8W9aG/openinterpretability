"""Unit tests for context-gated copy-bonus statistics and runners (#16258)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openinterpretability.capability.definitions import Question
from scripts.copy_bonus_gate import (
    _attn_out_weights,
    _extract_feature_dict,
    _forward_with_activations,
    _head_prefix_push,
    _leading_prefix_token,
    _open_rate,
    _score_with_gates,
    _slice_corpus_windows,
    _top_head_weights,
    collect_benchmark_with_gates,
    collect_corpus_split,
    collect_kl_with_gates,
)
from scripts.copy_bonus_gate_eval import evaluate_gated_benchmarks, run_random_gate_null
from scripts.copy_bonus_gate_stats import (
    LogisticGate,
    auroc,
    average_precision,
    batch_token_stats,
    calibrate_threshold,
    eval_choice_gated,
    eval_greedy_gated,
    eval_kl_gated,
    fit_logistic_gate,
    gate_classification_metrics,
    load_fitted_bonuses,
    logit_prob,
    select_best_c,
    token_top,
)
from scripts.copy_bonus_stats import TokenStats, token_stats


def _make_stat(y_in: bool, wins_own: bool, margin: float, base_top: bool) -> TokenStats:
    """Create a synthetic TokenStats record for deterministic tests.

    Args:
        y_in: Whether target is in prefix.
        wins_own: Whether target leads its partition.
        margin: Boundary bonus value.
        base_top: Whether target is top-1 at bonus 0.

    Returns:
        Synthetic :class:`TokenStats`.
    """
    return TokenStats(
        y_in=y_in,
        wins_own=wins_own,
        margin=margin,
        base_top=base_top,
        y_logit=1.0,
        lse_in=1.5,
        lse_out=2.0,
    )


def test_logit_prob_and_token_top():
    """Verify clipped log-odds and per-token greedy threshold logic."""
    assert math.isclose(logit_prob(0.5), 0.0, abs_tol=1e-12)
    assert logit_prob(0.0) < -10.0
    assert logit_prob(1.0) > 10.0

    copy_miss = _make_stat(True, True, 0.4, False)
    assert not token_top(copy_miss, 0.0)
    assert not token_top(copy_miss, 0.3)
    assert token_top(copy_miss, 0.5)

    noncopy_hit = _make_stat(False, True, 0.4, True)
    assert token_top(noncopy_hit, 0.0)
    assert token_top(noncopy_hit, 0.3)
    assert not token_top(noncopy_hit, 0.5)

    loser = _make_stat(True, False, 0.0, False)
    assert not token_top(loser, 2.0)

    # Verify batch_token_stats matches reference token_stats across normal and near-1 prefix mass.
    scores = torch.tensor([[1.0, 2.0, 0.5, -1.0], [50.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    prefixes = [torch.tensor([0, 2]), torch.tensor([0])]
    targets = [0, 1]
    stats_out, v_stars = batch_token_stats(scores, prefixes, targets)
    assert v_stars == [0, 0]
    for i, got in enumerate(stats_out):
        ref = token_stats(scores[i], prefixes[i], targets[i])
        assert (got.y_in, got.wins_own, got.base_top) == (ref.y_in, ref.wins_own, ref.base_top)
        assert math.isclose(got.margin, ref.margin, abs_tol=1e-5)
        assert math.isclose(got.lse_in, ref.lse_in, abs_tol=1e-4)
        assert math.isclose(got.lse_out, ref.lse_out, abs_tol=1e-4)


def test_eval_greedy_choice_and_kl_gated():
    """Verify per-token gated greedy, multiple-choice, and KL evaluators."""
    items = [
        [_make_stat(True, True, 0.4, False)],
        [_make_stat(False, True, 0.4, True)],
    ]
    assert eval_greedy_gated(items, [[0.0], [0.0]]) == "01"
    assert eval_greedy_gated(items, [[0.6], [0.6]]) == "10"
    assert eval_greedy_gated(items, [[0.6], [0.0]]) == "11"

    opt0 = [TokenStats(True, True, 0.1, False, 1.0, 1.5, 2.0)]
    opt1 = [TokenStats(False, True, 0.1, True, 1.2, 1.5, 2.0)]
    choice_items = [([opt0, opt1], 0)]
    assert eval_choice_gated(choice_items, [[[0.0], [0.0]]]) == "0"
    assert eval_choice_gated(choice_items, [[[0.5], [0.5]]]) == "1"

    assert eval_kl_gated([], []) == 0.0
    assert eval_kl_gated([0.3, 0.7], [0.0, 0.0]) == 0.0
    kl_pos = eval_kl_gated([0.3, 0.7], [0.6, 0.0])
    assert kl_pos > 0.0


def test_auroc_ap_and_classification_metrics():
    """Verify tie-aware AUROC, AP, and operating-point rate calculations."""
    assert auroc([1, 1], [0.2, 0.8]) == 0.5
    assert auroc([0, 0], [0.2, 0.8]) == 0.5
    assert math.isclose(auroc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)
    assert math.isclose(auroc([0, 1], [0.5, 0.5]), 0.5)

    assert average_precision([0, 0], [0.1, 0.9]) == 0.0
    assert math.isclose(average_precision([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)

    m = gate_classification_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert m["n"] == 4
    assert math.isclose(m["true_copy_recall"], 0.5)
    assert math.isclose(m["false_copy_rate"], 0.5)
    assert math.isclose(m["precision"], 0.5)
    assert math.isclose(m["open_rate"], 0.5)

    empty = gate_classification_metrics([], [], 0.5)
    assert empty["open_rate"] == 0.0


def test_fit_select_and_calibrate_gate():
    """Verify deterministic L-BFGS logistic fitting, C selection, and threshold calibration."""
    x_tr = torch.tensor([[-2.0, 0.1], [-1.5, -0.2], [1.5, 0.3], [2.0, -0.1]])
    y_tr = torch.tensor([0.0, 0.0, 1.0, 1.0])
    x_va = torch.tensor([[-1.0, 0.0], [1.2, 0.0]])
    y_va = torch.tensor([0.0, 1.0])

    gate, score = select_best_c(x_tr, y_tr, x_va, y_va, candidates=(0.1, 1.0))
    assert math.isclose(score, 1.0)
    probs = gate.predict_proba(x_va).tolist()
    assert probs[1] > probs[0]

    with pytest.raises(ValueError, match="candidates"):
        select_best_c(x_tr, y_tr, x_va, y_va, candidates=())

    val_stats = [
        _make_stat(False, True, 0.4, True),
        _make_stat(True, True, 0.4, False),
    ]
    tau, net = calibrate_threshold(val_stats, [0.2, 0.8], bonus=0.6, grid=(0.0, 0.5, 1.0))
    assert tau == 0.5
    assert net == 1


def test_evaluate_gated_benchmarks_and_random_null(tmp_path):
    """Verify soft, hard, oracle evaluations, rate-matched random null, and bonus loader."""
    greedy_items = [
        [_make_stat(True, True, 0.4, False)],
        [_make_stat(False, True, 0.4, True)],
    ]
    opt0 = [TokenStats(True, True, 0.1, False, 1.0, 1.5, 2.0)]
    opt1 = [TokenStats(False, True, 0.1, True, 1.2, 1.5, 2.0)]
    choice_items = [([opt0, opt1], 0)]
    stats_map = {
        "g": ("greedy", greedy_items, [True, False]),
        "c": ("choice", choice_items, []),
    }
    probs_map = {
        "g": [[0.9], [0.1]],
        "c": [[[0.8], [0.8]]],
    }
    base_bits = {"g": "01", "c": "0"}
    kl_probs = [0.4, 0.6]
    kl_gate_probs = [0.9, 0.1]

    hard = evaluate_gated_benchmarks(
        stats_map, probs_map, base_bits, kl_probs, kl_gate_probs, 0.6, "hard", threshold=0.5
    )
    assert hard["benchmarks"]["g"]["net"] == 1
    assert hard["benchmarks"]["g"]["gate_metrics"]["auroc"] == 1.0
    assert hard["benchmarks"]["c"]["net"] == 1

    soft = evaluate_gated_benchmarks(
        stats_map, probs_map, base_bits, kl_probs, kl_gate_probs, 0.6, "soft"
    )
    assert soft["benchmarks"]["g"]["net"] == 1

    oracle = evaluate_gated_benchmarks(
        stats_map, probs_map, base_bits, kl_probs, kl_gate_probs, 0.6, "oracle"
    )
    assert oracle["benchmarks"]["g"]["net"] == 1
    assert oracle["benchmarks"]["c"]["net"] == 1

    null_res = run_random_gate_null(
        stats_map, base_bits, kl_probs, {"g": 0.5, "c": 0.5}, 0.5, 0.6, draws=5, seed=7
    )
    assert null_res["draws"] == 5
    assert "net" in null_res["benchmarks"]["g"]

    res_file = tmp_path / "results.jsonl"
    res_file.write_text(
        "\n"
        + json.dumps({"table": "meta", "model": "m1"})
        + "\n"
        + json.dumps({"table": "arm", "arm": "missed", "model": "m1", "bonus": 0.65})
        + "\n",
        encoding="utf-8",
    )
    assert load_fitted_bonuses(res_file) == {"m1": 0.65}


class _FakeConv1D(nn.Module):
    """Minimal Conv1D-like module with transposed weight ``[in, out]``."""

    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(in_f, out_f))


class _FakeTinyModel(nn.Module):
    """Tiny causal LM stub for testing runner hooks and feature extraction."""

    def __init__(self, vocab: int = 16, d_model: int = 4, n_heads: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=n_heads, hidden_size=d_model)
        self.emb = nn.Embedding(vocab, d_model)
        self.attn_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
        x = self.emb(input_ids)
        x = x + self.attn_proj(x)
        h = self.norm(x)
        if logits_to_keep:
            h = h[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=self.lm_head(h))


class _FakeRunner:
    """Minimal NeuronHookRunner stub supporting final_norm, attn_out, and hooks."""

    def __init__(self, model: _FakeTinyModel) -> None:
        self.model = model
        self.n_layers = 1
        self.device = torch.device("cpu")

    def final_norm(self) -> nn.Module:
        return self.model.norm

    def attn_out(self, layer: int) -> nn.Module:
        return self.model.attn_proj

    def hooks(self, head_interventions=None):
        model = self.model

        class _Ctx:
            def __enter__(self_inner):
                self_inner.handles = []
                if head_interventions:
                    for fn in head_interventions.values():
                        self_inner.handles.append(
                            model.attn_proj.register_forward_pre_hook(
                                lambda _m, inp, f=fn: f(inp[0])
                            )
                        )

            def __exit__(self_inner, *_exc):
                for h in self_inner.handles:
                    h.remove()

        return _Ctx()


class _FakeTok:
    """Minimal whitespace tokenizer for deterministic corpus and benchmark tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(abs(hash(w)) % 14) + 1 for w in text.split()] or [1]


def test_runner_helpers_and_feature_pipeline(monkeypatch):
    """Verify attention-weight extraction, head push, corpus slicing, and benchmark collection."""
    torch.manual_seed(0)
    model = _FakeTinyModel()
    runner = _FakeRunner(model)

    w_o, n_heads, head_dim = _attn_out_weights(runner)
    assert w_o.shape == (1, 2, 2, 4)
    assert (n_heads, head_dim) == (2, 2)

    # Also verify non-Linear Conv1D branch.
    conv_runner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=2, hidden_size=4)),
        n_layers=1,
        attn_out=lambda _l: _FakeConv1D(4, 4),
    )
    w_conv, _, _ = _attn_out_weights(conv_runner)
    assert w_conv.shape == (1, 2, 2, 4)

    push = _head_prefix_push(torch.ones(3, 1, 2, 2), w_o, torch.ones(3, 4))
    assert push.shape == (3, 2)

    assert _leading_prefix_token(torch.tensor([0.1, 2.0, 5.0, 1.0]), torch.tensor([0, 1])) == 1
    assert _open_rate([[0.2, 0.8], [0.6]], 0.5) == pytest.approx(2 / 3)
    assert _open_rate([], 0.5) == 0.0

    feats = _extract_feature_dict(torch.ones(2, 4), torch.ones(2, 2), torch.zeros(2, 1))
    assert feats["combined_probe"].shape == (2, 7)

    dummy_gate = LogisticGate(
        mean=torch.zeros(2, dtype=torch.float64),
        std=torch.ones(2, dtype=torch.float64),
        weight=torch.tensor([0.5, -0.3], dtype=torch.float64),
        bias=0.0,
        reg_c=1.0,
    )
    top_w = _top_head_weights(dummy_gate, 2, top_k=1)
    assert top_w["top_positive"][0]["head"] == "L0/H0"
    assert top_w["top_negative"][0]["head"] == "L0/H1"

    tok = _FakeTok()
    docs = [" ".join(f"w{i}_{k}" for k in range(70)) for i in range(5)] + ["leaked benchmark text"]
    tr_w, va_w, dropped = _slice_corpus_windows(tok, docs, ["leaked benchmark text"])
    assert dropped == 1
    assert len(tr_w) > 0 and len(va_w) > 0

    w_u = model.lm_head.weight.detach().float()
    w_u_mean = w_u.mean(dim=0)
    c_feats, c_labels, c_stats = collect_corpus_split(
        runner, tr_w[:2], w_o, w_u, w_u_mean, n_heads, head_dim
    )
    assert c_feats["hidden_probe"].shape[0] == len(c_stats) == c_labels.shape[0]

    synth_y = torch.tensor([i % 2 for i in range(len(c_stats))], dtype=torch.float32)
    gates = {
        name: fit_logistic_gate(c_feats[name], synth_y)
        for name in ("p_in", "hidden_probe", "head_probe", "combined_probe")
    }
    scored = _score_with_gates(gates, c_feats)
    assert len(scored["p_in"]) == len(c_stats)

    greedy_q = [Question(context="a b c d", options=(" e",), right=0)]
    g_st, g_cp, g_pr = collect_benchmark_with_gates(
        runner, tok, "greedy", greedy_q, gates, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    assert len(g_st) == 1 and len(g_cp) == 1 and len(g_pr["p_in"]) == 1

    choice_q = [Question(context="a b c d", options=(" e", " f"), right=1)]
    c_st, c_cp, c_pr = collect_benchmark_with_gates(
        runner, tok, "choice", choice_q, gates, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    assert len(c_st) == 1 and c_cp == [] and len(c_pr["p_in"][0]) == 2

    monkeypatch.setattr(
        "scripts.copy_bonus_gate_features.keep.sample_windows",
        lambda _tok, _n, corpus=None: (torch.tensor([[1, 2, 3, 2], [2, 3, 1, 3]]),),
    )
    kl_p, kl_gp = collect_kl_with_gates(runner, tok, gates, w_o, w_u, w_u_mean, n_heads, head_dim)
    assert len(kl_p) == 8 and len(kl_gp["p_in"]) == 8

    # Also exercise tuple-output branch of _forward_with_activations.
    logits, h_out, head_out = _forward_with_activations(
        runner, torch.tensor([[1, 2, 3, 4]]), 2, n_heads, head_dim
    )
    assert logits.shape == (1, 2, 16)
    assert h_out.shape == (1, 2, 4)
    assert head_out.shape == (1, 2, 1, 2, 2)
