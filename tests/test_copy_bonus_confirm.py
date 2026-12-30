"""Unit tests for scripts/copy_bonus_confirm.py (#16208)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.capability.definitions import Question
from scripts import copy_bonus_confirm as cbc
from scripts import copy_bonus_stats as cbs


def test_token_stats_and_eval_match_direct_logits():
    """Closed-form greedy, choice and KL evaluation match direct logit shifting."""
    torch.manual_seed(16208)
    vocab = 12
    scores_a = torch.randn(vocab)
    scores_b = torch.randn(vocab)
    prefix_a = torch.tensor([1, 3, 5])
    prefix_b = torch.tensor([2, 4])
    target_a, target_b = 3, 7  # target_a in prefix, target_b outside prefix

    st_a = cbs.token_stats(scores_a, prefix_a, target_a)
    st_b = cbs.token_stats(scores_b, prefix_b, target_b)

    mask_a = torch.zeros(vocab)
    mask_a[prefix_a] = 1.0
    mask_b = torch.zeros(vocab)
    mask_b[prefix_b] = 1.0

    for bonus in (0.0, 0.35, 0.7, 1.5, 5.0):
        # Greedy equivalence
        direct_a = int((scores_a + bonus * mask_a).argmax()) == target_a
        direct_b = int((scores_b + bonus * mask_b).argmax()) == target_b
        assert cbs.eval_greedy([[st_a], [st_b], [st_a, st_b]], bonus) == (
            f"{int(direct_a)}{int(direct_b)}{int(direct_a and direct_b)}"
        )

        # Choice equivalence
        lp_a = float((scores_a + bonus * mask_a).log_softmax(-1)[target_a])
        lp_b = float((scores_b + bonus * mask_b).log_softmax(-1)[target_b])
        expected = "1" if lp_a >= lp_b else "0"
        assert cbs.eval_choice([([[st_a], [st_b]], 0)], bonus) == expected

        # Exact KL equivalence
        p_a = scores_a.softmax(-1)
        p_b = scores_b.softmax(-1)
        kl_direct = 0.5 * (
            float((p_a * (p_a.log() - (scores_a + bonus * mask_a).log_softmax(-1))).sum())
            + float((p_b * (p_b.log() - (scores_b + bonus * mask_b).log_softmax(-1))).sum())
        )
        p_in_vals = [float(p_a[prefix_a].sum()), float(p_b[prefix_b].sum())]
        assert cbs.eval_kl(p_in_vals, bonus) == pytest.approx(kl_direct, abs=1e-5)

    assert cbs.eval_kl([], 0.7) == 0.0


def test_eval_greedy_non_winner_in_own_partition():
    """Both losing-own-partition and winning-own-partition margins behave exactly."""
    scores = torch.tensor([1.0, 5.0, 2.0, 0.0])  # token 1 beats token 0 inside prefix
    st_lose = cbs.token_stats(scores, torch.tensor([0, 1]), target=0)
    assert not st_lose.wins_own
    assert cbs.eval_greedy([[st_lose]], 10.0) == "0"
    # Winning own partition: y_in=True flips on when bonus > margin; y_in=False flips off
    scores_in = torch.tensor([2.0, 0.0, 3.0, 0.0])  # prefix [0,1], target 0 (margin 1.0)
    st_in = cbs.token_stats(scores_in, torch.tensor([0, 1]), target=0)
    assert cbs.eval_greedy([[st_in]], 0.5) == "0" and cbs.eval_greedy([[st_in]], 1.5) == "1"
    scores_out = torch.tensor([2.0, 0.0, 3.0, 0.0])  # prefix [0,1], target 2 (margin 1.0)
    st_out = cbs.token_stats(scores_out, torch.tensor([0, 1]), target=2)
    assert cbs.eval_greedy([[st_out]], 0.5) == "1" and cbs.eval_greedy([[st_out]], 1.5) == "0"


def test_paired_counts_subset_and_summarize():
    """Paired counts, subset filtering and draw summaries compute exact values."""
    counts = cbs.paired_counts("0101", "1100")
    assert counts == {
        "items": 4,
        "base_right": 2,
        "right": 2,
        "gains": 1,
        "losses": 1,
        "net": 0,
    }
    assert cbs.subset_bits("0101", [True, False, True, False]) == "00"
    summary = cbs.summarize_values([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["median"] == pytest.approx(3.0)
    assert summary["mean"] == pytest.approx(3.0)
    assert summary["min"] == 1.0 and summary["max"] == 5.0


def test_extract_wikitext_questions_filters_and_limits():
    """WikiText extractor skips headings/short lines, trims punctuation and honours limit."""
    long_body = " ".join(["alpha"] * 45 + ["beta", "123", "."])
    short_line = "too short"
    heading = "= Heading ="
    qs = cbs.extract_wikitext_questions(["", heading, short_line, long_body, long_body], limit=1)
    assert len(qs) == 1
    assert qs[0].options == (" beta",)
    # Also test normal loop completion when limit is not reached
    qs_all = cbs.extract_wikitext_questions([long_body], limit=5)
    assert len(qs_all) == 1
    # Also test when all trailing tokens are non-alphabetic so chunk drops below 40
    non_alpha = " ".join(["123"] * 45)
    assert cbs.extract_wikitext_questions([non_alpha], limit=5) == []


class _TinyModel(torch.nn.Module):
    """Minimal deterministic causal model for testing collection helpers."""

    def __init__(self, vocab: int = 16):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.linspace(-1.0, 1.0, vocab))

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        bsz, seq = input_ids.shape
        out = self.bias.view(1, 1, -1).expand(bsz, seq, -1).clone()
        # Slightly boost token (prev + 1) % vocab
        nxt = (input_ids + 1) % self.bias.shape[0]
        boost = torch.full_like(nxt.unsqueeze(-1), 0.5, dtype=out.dtype)
        out.scatter_add_(2, nxt.unsqueeze(-1), boost)
        if logits_to_keep is not None:
            out = out[:, -logits_to_keep:]
        return SimpleNamespace(logits=out)


class _WordTok:
    """Simple integer-word tokenizer for unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(w) % 16 for w in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def test_collect_stats_kl_proxies_and_draws(monkeypatch, tmp_path):
    """End-to-end check of stats collection, KL probs, proxy terms, draws and stored loader."""
    model = _TinyModel()
    tok = _WordTok()

    # Greedy stats + copyable flag
    q_greedy = [Question("1 2 3", (" 2",)), Question("1 2 3", (" 9",))]
    g_stats, copyable = cbc.collect_benchmark_stats(model, tok, "greedy", q_greedy)
    assert copyable == [True, False]

    # Choice stats
    q_choice = [Question("1 2 3", (" 2", " 9"), right=0)]
    c_stats, c_copy = cbc.collect_benchmark_stats(model, tok, "choice", q_choice)
    assert c_copy == [] and len(c_stats) == 1

    # KL probs through mocked sample_windows
    monkeypatch.setattr(cbc.keep, "sample_windows", lambda t, n: (torch.tensor([[1, 2, 3]]),))
    kl_probs = cbc.collect_kl_probs(model, tok, "cpu")
    assert len(kl_probs) == 3 and all(0.0 < p < 1.0 for p in kl_probs)

    # Proxy step terms
    terms = cbc.proxy_step_terms(model, tok, [{"prompt": "1 2 3", "token": " 2"}])
    assert len(terms) == 1 and 0.0 < terms[0] < 1.0

    # Extract model proxies (with mocked copy_sites)
    monkeypatch.setattr(cbc.px, "copy_sites", lambda t, text, rng: [(text, 2)])
    missed, surface, total_sites, dropped = cbc.extract_model_proxies(
        model, tok, ["1 2 3", "2 3 4"], ["9 9 9"], max_proxies=1
    )
    assert total_sites == 2 and dropped == 0 and len(missed) == 1 and len(surface) == 1

    # Evaluate bonus + random draws + summarize
    stats_map = {"g": ("greedy", g_stats, copyable), "c": ("choice", c_stats, [])}
    base_bits = {"g": cbs.eval_greedy(g_stats, 0.0), "c": cbs.eval_choice(c_stats, 0.0)}
    ev = cbs.evaluate_bonus(0.5, stats_map, base_bits, kl_probs, include_bits=True)
    assert "copyable" in ev["benchmarks"]["g"] and "bits" in ev["benchmarks"]["g"]
    draws = cbs.run_random_draws(
        [0.4, 0.6, 0.8], stats_map, base_bits, kl_probs, draws=3, draw_size=2
    )
    assert len(draws) == 3
    summary = cbs.summarize_draw_rows(draws)
    assert math.isfinite(summary["bonus"]["median"]) and "g" in summary["benchmarks"]

    # Stored Pythia proxy loader + write_row
    pfile = tmp_path / "proxies.jsonl"
    rows = [
        {"table": "metadata"},
        {"table": "proxy", "arm": "mechanism", "matched": True, "prompt": "a", "token": "b"},
        {"table": "proxy", "arm": "mechanism", "matched": False, "prompt": "c", "token": "d"},
        {"table": "proxy", "arm": "surface", "prompt": "e", "token": "f"},
    ]
    with pfile.open("w", encoding="utf-8") as f:
        for r in rows:
            cbs.write_row(f, r)
    matched, missed_l, unmatched, surf_l = cbs.load_pythia_stored_proxies(pfile)
    assert (len(matched), len(missed_l), len(unmatched), len(surf_l)) == (1, 2, 1, 1)
