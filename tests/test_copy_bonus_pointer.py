"""Unit tests for lightweight token-level pointer heads (#16465)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from scripts.copy_bonus_pointer import _eval_packed
from scripts.copy_bonus_pointer_eval import (
    aggregate_prefix_mass,
    build_pointer_kl_position,
    build_pointer_position_from_base,
    calibrate_strength_for_kl,
    eval_pointer_choice,
    eval_pointer_greedy,
    eval_pointer_kl,
    extract_base_position_stats,
    pointer_diagnostics,
    pointer_token_logprob,
    pointer_token_top,
    rescale_sentinel,
)
from scripts.copy_bonus_pointer_features import _deterministic_key_perm
from scripts.copy_bonus_pointer_model import (
    PointerHead,
    WindowBatchData,
    build_key_states,
    logit_bonus_window_loss,
    make_random_init_head,
    mixture_window_loss,
    train_pointer_head,
)


def _synthetic_window_data(
    n_win: int = 8,
    seq_len: int = 12,
    d_model: int = 8,
    vocab: int = 20,
    seed: int = 7,
) -> tuple[WindowBatchData, torch.Tensor]:
    """Build synthetic frozen-state window data with exact base logits."""
    gen = torch.Generator().manual_seed(seed)
    h_seq = torch.randn(n_win, seq_len, d_model, generator=gen)
    ids = torch.randint(0, vocab, (n_win, seq_len), generator=gen)
    # Plant repeating tokens so copyable targets occur frequently.
    for row in range(n_win):
        ids[row, 6] = ids[row, 2]
        ids[row, 9] = ids[row, 4]
    logits = torch.randn(n_win, seq_len - 1, vocab, generator=gen)
    t_len = seq_len - 1
    p_base_target = torch.empty(n_win, t_len)
    lse_out = torch.empty(n_win, t_len)
    target_logit = torch.empty(n_win, t_len)
    prefix_logits = torch.full((n_win, t_len, t_len), float("-inf"))
    first_occ = torch.zeros((n_win, t_len, t_len), dtype=torch.bool)
    nll_sum, nll_cnt = 0.0, 0
    for row in range(n_win):
        seen: dict[int, int] = {}
        for t in range(t_len):
            tok_t = int(ids[row, t])
            if tok_t not in seen:
                seen[tok_t] = t
            vec = logits[row, t]
            y_id = int(ids[row, t + 1])
            lse_t = float(torch.logsumexp(vec, dim=0))
            target_logit[row, t] = float(vec[y_id])
            p_base_target[row, t] = math.exp(float(vec[y_id]) - lse_t)
            if t >= 4:
                nll_sum += lse_t - float(vec[y_id])
                nll_cnt += 1
            for tok_id, pos in seen.items():
                prefix_logits[row, t, pos] = float(vec[tok_id])
                first_occ[row, t, pos] = True
            masked = vec.clone()
            masked[list(seen.keys())] = float("-inf")
            lse_out[row, t] = float(torch.logsumexp(masked, dim=0))
    data = WindowBatchData(
        h_seq=h_seq,
        ids=ids,
        p_base_target=p_base_target,
        lse_out=lse_out,
        target_logit=target_logit,
        prefix_logits=prefix_logits,
        first_occ=first_occ,
        base_nll=nll_sum / max(nll_cnt, 1),
    )
    return data, logits


def test_build_key_states_modes_and_error() -> None:
    """Verify key state shapes and unknown-mode error."""
    h = torch.randn(2, 5, 4)
    assert build_key_states(h, "curr").shape == (2, 5, 4)
    prev = build_key_states(h, "prev")
    assert prev.shape == (2, 5, 4)
    assert torch.allclose(prev[:, 0], torch.zeros(2, 4))
    assert torch.allclose(prev[:, 1:], h[:, :-1])
    dual = build_key_states(h, "dual")
    assert dual.shape == (2, 5, 8)
    with pytest.raises(ValueError, match="Unknown key_mode"):
        build_key_states(h, "bad")


@pytest.mark.parametrize("key_mode", ["prev", "curr", "dual"])
@pytest.mark.parametrize("use_dist", [True, False])
def test_score_query_matches_forward_window(key_mode: str, use_dist: bool) -> None:
    """Single-query scoring must match batched forward_window exactly."""
    torch.manual_seed(11)
    h = torch.randn(1, 7, 8)
    head = PointerHead(
        d_model=8,
        mean=torch.zeros(8),
        std=torch.ones(8),
        key_mode=key_mode,
        use_dist=use_dist,
        head_mode="mixture",
        rank=4,
    )
    with torch.no_grad():
        alpha_w, g_w = head.forward_window(h)
        for q_idx in range(7):
            alpha_q, g_q = head.score_query(h[0, : q_idx + 1], q_idx)
            assert math.isclose(g_q, float(g_w[0, q_idx]), rel_tol=1e-5, abs_tol=1e-6)
            assert torch.allclose(alpha_q, alpha_w[0, q_idx, : q_idx + 1], atol=1e-6)
            assert math.isclose(float(alpha_q.sum()) + g_q, 1.0, abs_tol=1e-6)
        # Also exercise key permutation branch.
        n_keys = 6 if key_mode == "curr" else 5
        perm = _deterministic_key_perm(n_keys, 16501, 0)
        alpha_p, g_p = head.score_query(h[0, :6], 5, key_perm=perm)
        assert math.isclose(float(alpha_p.sum()) + g_p, 1.0, abs_tol=1e-6)


def test_window_losses_match_full_vocabulary_reference() -> None:
    """Both mixture and logit-bonus window losses match exact full-vocab NLL."""
    data, logits = _synthetic_window_data()
    head_mix = PointerHead(8, torch.zeros(8), torch.ones(8), "dual", True, "mixture", rank=4)
    with torch.no_grad():
        alpha, g = head_mix.forward_window(data.h_seq)
        fast_mix = float(mixture_window_loss(alpha, g, data.ids, data.p_base_target, min_pos=4))
    probs = F.softmax(logits, dim=-1)
    ref_terms = []
    for row in range(data.ids.shape[0]):
        for t in range(4, data.ids.shape[1] - 1):
            p_mix = float(g[row, t]) * probs[row, t].clone()
            for j in range(t + 1):
                p_mix[int(data.ids[row, j])] += float(alpha[row, t, j])
            y = int(data.ids[row, t + 1])
            ref_terms.append(-math.log(float(p_mix[y])))
    assert math.isclose(fast_mix, sum(ref_terms) / len(ref_terms), rel_tol=1e-5, abs_tol=1e-5)

    head_log = PointerHead(8, torch.zeros(8), torch.ones(8), "dual", True, "logit_bonus", rank=4)
    with torch.no_grad():
        alpha_l, _ = head_log.forward_window(data.h_seq)
        scale = head_log.bonus_scale()
        fast_log = float(
            logit_bonus_window_loss(
                alpha_l,
                data.ids,
                data.prefix_logits,
                data.first_occ,
                data.lse_out,
                data.target_logit,
                scale,
                min_pos=4,
            )
        )
    ref_log = []
    for row in range(data.ids.shape[0]):
        for t in range(4, data.ids.shape[1] - 1):
            s_vec = logits[row, t].clone()
            for j in range(t + 1):
                s_vec[int(data.ids[row, j])] += float(scale) * float(alpha_l[row, t, j])
            y = int(data.ids[row, t + 1])
            ref_log.append(float(torch.logsumexp(s_vec, dim=0) - s_vec[y]))
    assert math.isclose(fast_log, sum(ref_log) / len(ref_log), rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.parametrize("head_mode", ["mixture", "logit_bonus"])
def test_train_pointer_head_and_random_init(head_mode: str) -> None:
    """Training produces a valid checkpoint and random-init helper runs cleanly."""
    train_data, _ = _synthetic_window_data(n_win=12, seed=1)
    val_data, _ = _synthetic_window_data(n_win=4, seed=2)
    res = train_pointer_head(
        train_data,
        val_data,
        key_mode="dual",
        use_dist=True,
        head_mode=head_mode,
        seed=42,
        device="cpu",
        epochs=3,
    )
    assert res.param_count > 0
    assert 0 <= res.best_epoch <= 3
    assert math.isclose(res.val_nll_delta, res.best_val_nll - res.base_val_nll, abs_tol=1e-6)
    rand_h = make_random_init_head(train_data, seed=99)
    assert rand_h.param_count() == res.head.param_count() or head_mode == "logit_bonus"


@pytest.mark.parametrize("head_mode", ["mixture", "logit_bonus"])
def test_eval_position_logprob_top_and_kl_exact(head_mode: str) -> None:
    """Evaluators match explicit full-vocabulary probability and KL calculations."""
    torch.manual_seed(3)
    scores = torch.tensor([0.2, 1.5, -0.3, 2.0, 0.4, 0.1])
    prefix_ids = [1, 4, 1, 2]
    alpha = [0.15, 0.25, 0.10, 0.10]
    g = 0.40
    scale = 1.2
    strength = 1.5
    base = extract_base_position_stats(scores, prefix_ids, 4)
    pos = build_pointer_position_from_base(base, prefix_ids, alpha, g, head_mode, bonus_scale=scale)
    assert pos.target_in_idx >= 0
    assert pointer_token_top(pos, 0.0) == pos.base_top
    assert math.isclose(
        pointer_token_logprob(pos, 0.0),
        float(F.log_softmax(scores, dim=0)[4]),
        abs_tol=1e-6,
    )

    p_base = F.softmax(scores, dim=0)
    kl_pos = build_pointer_kl_position(p_base, prefix_ids, alpha, g, head_mode, bonus_scale=scale)
    assert eval_pointer_kl([kl_pos], 0.0) == 0.0
    assert eval_pointer_kl([], 1.0) == 0.0

    if head_mode == "mixture":
        g_eff, ptr_fac = rescale_sentinel(g, strength)
        p_new = g_eff * p_base.clone()
        for tid, w in zip(prefix_ids, alpha, strict=True):
            p_new[tid] += ptr_fac * w
    else:
        s_new = scores.clone()
        for tid, w in zip(prefix_ids, alpha, strict=True):
            s_new[tid] += (strength * scale) * w
        p_new = F.softmax(s_new, dim=0)

    expected_top = int(p_new.argmax()) == 4
    expected_lp = math.log(float(p_new[4]))
    expected_kl = float((p_base * (p_base.log() - p_new.log())).sum())
    assert pointer_token_top(pos, strength) == expected_top
    assert math.isclose(pointer_token_logprob(pos, strength), expected_lp, abs_tol=1e-5)
    assert math.isclose(eval_pointer_kl([kl_pos], strength), expected_kl, abs_tol=1e-5)

    # Verify KL calibration hits target KL accurately.
    assert calibrate_strength_for_kl([kl_pos], 0.0) == 0.0
    st = calibrate_strength_for_kl([kl_pos], expected_kl)
    assert math.isclose(eval_pointer_kl([kl_pos], st), expected_kl, abs_tol=1e-4)


def test_greedy_choice_diagnostics_and_edge_cases() -> None:
    """Exercise greedy/choice evaluators, near-1 prefix mass, and diagnostics."""
    # Trigger the else branch in build_pointer_position where all mass is in prefix.
    scores = torch.tensor([10.0, 10.0, -50.0])
    b1 = extract_base_position_stats(scores, [0, 1], 1)
    b2 = extract_base_position_stats(scores, [0, 1], 2)
    b3 = extract_base_position_stats(scores, [0, 1], 0)
    pos1 = build_pointer_position_from_base(b1, [0, 1], [0.1, 0.7], 0.2, "mixture")
    pos2 = build_pointer_position_from_base(b2, [0, 1], [0.2, 0.1], 0.7, "mixture")
    pos3 = build_pointer_position_from_base(b3, [0, 1], [0.7, 0.1], 0.2, "mixture")
    pos4 = build_pointer_position_from_base(b1, [0, 1], [0.7, 0.1], 0.2, "logit_bonus", 5.0)
    assert rescale_sentinel(0.5, 0.0) == (1.0, 0.0)
    assert pointer_token_top(pos4, 1.0) is False
    uniq, mass = aggregate_prefix_mass([2, 0, 2], [0.1, 0.2, 0.3])
    assert uniq == (0, 2) and math.isclose(mass[1], 0.4)
    # Exercise p_v == 0.0 skip branch in mixture KL divergence.
    kl_zero = build_pointer_kl_position(
        torch.tensor([0.0, 1.0, 0.0]), [0, 1], [0.2, 0.3], 0.5, "mixture"
    )
    assert eval_pointer_kl([kl_zero], 1.0) > 0.0

    bits_g = eval_pointer_greedy([[pos1], [pos2]], 1.0)
    assert bits_g == "10"
    counts_g = _eval_packed("greedy", [[pos1], [pos2]], [True, False], "00", 1.0)
    assert counts_g["net"] == 1 and counts_g["copyable_net"] == 1

    bits_c = eval_pointer_choice([([[pos1], [pos2]], 0)], 1.0)
    assert bits_c == "1"
    counts_c = _eval_packed("choice", [([[pos1], [pos2]], 0)], [False], "0", 1.0)
    assert counts_c["net"] == 1

    diag = pointer_diagnostics([pos1, pos2, pos3, pos4])
    assert diag["ptr_top1_acc_copyable"] == pytest.approx(2.0 / 3.0)
    assert diag["ptr_top1_acc_missed"] == pytest.approx(0.5)
