"""Tests for token-selective copy-bonus statistics and evaluators (#16413)."""

from __future__ import annotations

import io
import json
import math

import pytest
import torch

from openinterpretability.capability.definitions import Question
from scripts.copy_bonus_selective import (
    _eval_benchmark_mechanism,
    _scale_nested_probs,
    write_selective_evaluations,
)
from scripts.copy_bonus_selective_eval import (
    calibrate_mechanism_scale,
    eval_selective_choice,
    eval_selective_greedy,
    eval_selective_kl,
    eval_selective_oracle,
    selective_nll_delta,
    selective_token_logprob,
    selective_token_top,
    summarize_benchmark_bits,
    token_oracle_top,
    uniform_oracle_top,
)
from scripts.copy_bonus_selective_features import (
    _pack_selective_outputs,
    average_all_head_attention,
    average_head_attention,
    draw_random_head_sets,
    rank_induction_heads,
)
from scripts.copy_bonus_selective_stats import (
    MECHANISMS,
    RANDOM_HEAD_DRAWS,
    aggregate_attention_to_tokens,
    batch_selective_positions,
    build_mechanism_weights,
    prefix_token_geometry,
    score_induction_heads_batch,
    selective_kl_position,
)


def _sample_position(
    scores: list[float],
    prefix: list[int],
    target: int,
    ind4: list[float],
    ind8: list[float] | None = None,
    all_a: list[float] | None = None,
    extra: dict[str, list[float]] | None = None,
):
    """Build a SelectivePosition from plain lists for unit tests."""
    return batch_selective_positions(
        torch.tensor([scores], dtype=torch.float32),
        [prefix],
        [target],
        [ind4],
        [ind8 if ind8 is not None else ind4],
        [all_a if all_a is not None else ind4],
        [extra] if extra is not None else None,
    )[0]


def test_prefix_geometry_and_attention_aggregation():
    """Verify unique sorting, recency distances, and pos-0 sink exclusion."""
    unique_ids, dists = prefix_token_geometry([5, 2, 5, 1])
    assert unique_ids == [1, 2, 5]
    assert dists == [0, 2, 1]
    # Pos 0 has weight 0.8 on token 5; skip_pos0=True excludes it.
    agg = aggregate_attention_to_tokens([5, 2, 5, 1], [0.8, 0.05, 0.1, 0.05], unique_ids)
    assert agg == pytest.approx((0.05, 0.05, 0.1))
    agg_all = aggregate_attention_to_tokens(
        [5, 2, 5, 1], [0.8, 0.05, 0.1, 0.05], unique_ids, skip_pos0=False
    )
    assert agg_all == pytest.approx((0.05, 0.05, 0.9))


def test_build_mechanism_weights_and_zero_attention():
    """Verify all mechanisms including zero-attention edge case."""
    w = build_mechanism_weights(
        [1.0, 2.5, 0.5], [4, 0, 20], [0.1, 0.4, 0.0], [0.2, 0.3, 0.0], [0.1, 0.1, 0.1]
    )
    assert set(w) == set(MECHANISMS)
    assert w["leading_only"] == (0.0, 1.0, 0.0)
    assert w["local_window_16"] == (1.0, 1.0, 0.0)
    assert w["recency_exp_8"][0] == pytest.approx(math.pow(2.0, -0.5))
    assert w["induction_top4_norm"] == pytest.approx((0.25, 1.0, 0.0))
    assert w["induction_top4_top1"] == (0.0, 1.0, 0.0)
    w_zero = build_mechanism_weights([1.0, 2.0], [0, 1], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    assert w_zero["induction_top4_norm"] == (0.0, 0.0)
    assert w_zero["induction_top4_top1"] == (0.0, 0.0)


def test_leading_only_matches_uniform_on_greedy_and_cuts_kl():
    """Leading-only gives identical greedy top-1 as uniform while cutting KL."""
    pos = _sample_position([0.1, 2.0, 1.8, 2.3, 0.2], [1, 2], target=1, ind4=[0.2, 0.5])
    assert selective_token_top(pos, "uniform", 0.0) is False
    assert selective_token_top(pos, "uniform", 0.5) is True
    assert selective_token_top(pos, "leading_only", 0.5) is True
    # Exact KL: leading_only boosts only token 1, whereas uniform boosts tokens 1 and 2.
    kl_pos = selective_kl_position(
        torch.tensor([0.1, 2.0, 1.8, 2.3, 0.2]),
        [1, 2],
        [0.2, 0.5],
        [0.2, 0.5],
        [0.2, 0.5],
        extra_rows={"rand_head_0": [0.1, 0.2]},
    )
    kl_pos_plain = selective_kl_position(
        torch.tensor([0.1, 2.0, 1.8, 2.3, 0.2]),
        [1, 2],
        [0.2, 0.5],
        [0.2, 0.5],
        [0.2, 0.5],
    )
    assert kl_pos_plain.p_in == pytest.approx(kl_pos.p_in)
    kl_u = eval_selective_kl([kl_pos], "uniform", 0.6)
    kl_l = eval_selective_kl([kl_pos], "leading_only", 0.6)
    assert kl_l < kl_u
    assert eval_selective_kl([], "uniform", 0.6) == 0.0
    assert eval_selective_kl([kl_pos], "uniform", 0.0) == 0.0


def test_token_oracle_beats_uniform_oracle_when_rival_prefix_leads():
    """Token oracle can recover a prefix target even when another prefix token leads."""
    # Prefix is [0, 1, 3]; token 0 has logit 2.0, target token 1 has 1.7, token 3 has 0.5.
    pos = _sample_position([2.0, 1.7, 1.0, 0.5], [0, 1, 3], target=1, ind4=[0.1, 0.8, 0.05])
    assert uniform_oracle_top(pos, 0.6) is False
    assert token_oracle_top(pos, 0.6) is True
    assert token_oracle_top(pos, 0.0) is False
    # Induction attention boosts token 1 (0.8) over token 0 (0.1) so it also recovers token 1.
    assert selective_token_top(pos, "induction_top4_raw", 0.6) is True
    # Non-copyable position leaves both oracles at base_top.
    nc = _sample_position([2.0, 1.7, 2.5, 0.5], [0, 1, 3], target=2, ind4=[0.1, 0.8, 0.05])
    assert uniform_oracle_top(nc, 1.0) is True
    assert token_oracle_top(nc, 1.0) is True
    assert eval_selective_oracle([[pos], [nc]], 0.6, "uniform") == "01"
    assert eval_selective_oracle([[pos], [nc]], 0.6, "token") == "11"


def test_logprob_nll_choice_and_calibration():
    """Verify exact shifted log-probability, NLL delta, choice eval, and calibration."""
    pos_in = _sample_position([0.0, 1.0, 1.4, 0.0], [1], target=1, ind4=[0.9])
    pos_out = _sample_position([0.0, 1.0, 1.4, 0.0], [1], target=2, ind4=[0.1])
    # Exact log-prob matches direct softmax computation.
    scores = torch.tensor([0.0, 1.0, 1.4, 0.0])
    shifted = scores.clone()
    shifted[1] += 0.6
    expected_lp = float(torch.log_softmax(shifted, dim=0)[1])
    assert selective_token_logprob(pos_in, "uniform", 0.6) == pytest.approx(expected_lp, abs=1e-5)
    assert selective_token_logprob(pos_in, "uniform", 0.0) == pytest.approx(
        float(torch.log_softmax(scores, dim=0)[1]), abs=1e-5
    )
    assert selective_nll_delta([], "uniform", 0.5) == 0.0
    assert selective_nll_delta([pos_in], "uniform", 0.6) < 0.0
    assert selective_nll_delta([pos_out], "uniform", 0.6) > 0.0
    # Choice evaluation with scalar and nested bonuses.
    choice_items = [([[pos_in], [pos_out]], 0)]
    assert eval_selective_choice(choice_items, "uniform", 0.6) == "1"
    assert eval_selective_choice(choice_items, "uniform", [[[0.6], [0.6]]]) == "1"
    assert eval_selective_greedy([[pos_in], [pos_out]], "uniform", [[0.6], [0.0]]) == "11"
    # Calibration picks positive scale on pos_in and 0.0 on purely non-copyable pos_out.
    scale_in, nll_in, _ = calibrate_mechanism_scale([pos_in], "uniform", 0.5, scale_grid=(1.0, 2.0))
    assert scale_in == 2.0 and nll_in < 0.0
    scale_out, nll_out, net_out = calibrate_mechanism_scale(
        [pos_out], "uniform", 0.5, scale_grid=(1.0, 2.0)
    )
    assert scale_out == 0.0 and nll_out == 0.0 and net_out == 0


def test_score_induction_heads_batch_and_head_helpers():
    """Verify prefix-matching induction scoring and head-averaging helpers."""
    # Position q=1 skips adjacent k=0. Position q=4 targets {1, 2}, and q=5 targets {3}.
    ids = torch.tensor([[10, 10, 20, 30, 10, 20]])
    attn_l0 = torch.zeros((1, 2, 6, 6))
    attn_l0[0, 0, 4, 1] = 0.5
    attn_l0[0, 0, 4, 2] = 0.4
    attn_l0[0, 0, 5, 3] = 0.7
    attn_l0[0, 1, 4, 0] = 1.0
    attn_l0[0, 1, 5, 0] = 1.0
    sums, count = score_induction_heads_batch(ids, [attn_l0])
    assert count == 2
    assert sums[0, 0].item() == pytest.approx(1.6)
    assert sums[0, 1].item() == pytest.approx(0.0)
    ranked = rank_induction_heads(sums / count)
    assert ranked[0]["layer"] == 0 and ranked[0]["head"] == 0
    assert ranked[0]["score"] == pytest.approx(0.8)
    assert average_head_attention([attn_l0], 0, 4, 4, [(0, 0)]) == pytest.approx(
        [0.0, 0.5, 0.4, 0.0]
    )
    assert average_all_head_attention([attn_l0], 0, 4, 4) == pytest.approx([0.5, 0.25, 0.2, 0.0])
    rsets = draw_random_head_sets(2, 4, k=2, draws=3, seed=7)
    assert len(rsets) == 3 and all(len(s) == 2 for s in rsets)


def test_batch_selective_positions_matches_single():
    """Verify vectorized batch_selective_positions matches selective_position."""
    s1 = [0.1, 2.0, 1.8, 2.3, 0.2]
    s2 = [2.0, 1.7, 1.0, 0.5, 0.1]
    single1 = _sample_position(s1, [1, 2], 1, [0.2, 0.5], extra={"rand_head_0": [0.1, 0.3]})
    single2 = _sample_position(s2, [0, 1], 2, [0.1, 0.8])
    batched = batch_selective_positions(
        torch.tensor([s1, s2], dtype=torch.float32),
        [[1, 2], [0, 1]],
        [1, 2],
        [[0.2, 0.5], [0.1, 0.8]],
        [[0.2, 0.5], [0.1, 0.8]],
        [[0.2, 0.5], [0.1, 0.8]],
        [{"rand_head_0": [0.1, 0.3]}, None],
    )
    for got, exp in zip(batched, [single1, single2], strict=True):
        assert got.target_id == exp.target_id
        assert got.target_in_idx == exp.target_in_idx
        assert got.base_top == exp.base_top
        assert got.max_out_id == exp.max_out_id
        assert got.max_out_logit == pytest.approx(exp.max_out_logit)
        assert got.lse_all == pytest.approx(exp.lse_all, abs=1e-5)
        assert got.lse_out == pytest.approx(exp.lse_out, abs=1e-4)
        assert got.p_in == pytest.approx(exp.p_in, abs=1e-5)
        assert got.weights.keys() == exp.weights.keys()
    # Also test extra_rows_list=None path.
    batched_plain = batch_selective_positions(
        torch.tensor([s2], dtype=torch.float32),
        [[0, 1]],
        [2],
        [[0.1, 0.8]],
        [[0.1, 0.8]],
        [[0.1, 0.8]],
    )
    assert len(batched_plain) == 1


def test_pack_outputs_and_write_evaluations():
    """Verify output packing, scaling, and full evaluation table emission."""
    extra = {f"rand_head_{i}": [0.2, 0.3] for i in range(RANDOM_HEAD_DRAWS)}
    p_cp = _sample_position([0.1, 1.5, 1.7, 0.0], [1, 3], target=1, ind4=[0.7, 0.1], extra=extra)
    p_nc = _sample_position([0.1, 1.5, 1.7, 0.0], [1, 3], target=2, ind4=[0.1, 0.1], extra=extra)
    q_g = [Question(context="a", options=("b",)), Question(context="c", options=("d",))]
    packed_g, cp_g, gp_g = _pack_selective_outputs("greedy", q_g, [[p_cp], [p_nc]], [[0.5], [0.2]])
    assert cp_g == [True, False] and gp_g == [[0.5], [0.2]]
    q_c = [Question(context="a", options=("x", "y"), right=0)]
    packed_c, cp_c, gp_c = _pack_selective_outputs("choice", q_c, [[p_cp], [p_nc]], [[0.5], [0.2]])
    assert cp_c == [True] and len(packed_c) == 1
    assert _scale_nested_probs("greedy", gp_g, 2.0) == [[1.0], [0.4]]
    assert _scale_nested_probs("choice", gp_c, 2.0) == [[[1.0], [0.4]]]
    assert summarize_benchmark_bits("01", "11", [True, False])["copyable_net"] == 1
    assert _eval_benchmark_mechanism("choice", packed_c, cp_c, "1", "uniform", 0.5)["items"] == 1
    kl_pos = selective_kl_position(
        torch.tensor([0.1, 1.5, 1.7, 0.0]), [1, 3], [0.7, 0.1], [0.7, 0.1], [0.3, 0.3], extra
    )
    buf = io.StringIO()
    bench_map = {
        "lambada-heldout": ("greedy", packed_g, cp_g, gp_g),
        "wikitext-fresh": ("greedy", packed_g, cp_g, gp_g),
        "arc-easy": ("choice", packed_c, cp_c, gp_c),
    }
    base_bits = {"lambada-heldout": "01", "wikitext-fresh": "01", "arc-easy": "1"}
    write_selective_evaluations(
        "test-model", 0.5, [p_cp, p_nc], bench_map, base_bits, [kl_pos], [0.4], buf
    )
    rows = [json.loads(line) for line in buf.getvalue().splitlines()]
    tables = {r["table"] for r in rows}
    assert tables == {
        "mechanism_scale",
        "corpus_calibrated",
        "gated_selective",
        "random_head_null",
        "oracle",
    }
