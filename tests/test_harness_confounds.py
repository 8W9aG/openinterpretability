from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.schemas import ConfoundProfile, TokenStat
from openinterpretability.core.stats import spearman
from openinterpretability.harness.scanning.confounds import (
    LENGTH_RATIO_WARN,
    LENGTH_SEPARATION_WARN,
    ConfoundAccumulator,
    baseline_predictions,
    length_ratio,
    length_separation,
    length_warning,
)
from tests.conftest import FakeTokenizer


def test_an_empty_batch_adds_nothing_and_gives_an_empty_profile():
    acc = ConfoundAccumulator()
    empty = torch.zeros(0, dtype=torch.long)
    acc.update(empty, empty, torch.zeros(0))
    assert acc.token == {} and acc.position == {}
    profile = acc.finalize(None)
    assert (profile.token_r2, profile.position_r2, profile.frequency_correlation) == (0, 0, 0)
    assert profile.trigger_tokens == [] and profile.position_means == []
    assert profile.min_count == 3


def test_the_variance_explained_with_nothing_added_is_zero():
    # finalize returns early before this, so only a direct call reaches the guard.
    assert ConfoundAccumulator()._r2({}) == 0.0


def test_accumulator_precision_growth_in_place_and_exact_r2_bounds():
    acc = ConfoundAccumulator()
    assert acc.total.dtype == torch.float64

    # Grow to size 2, update in place at size 2, then grow to size 4.
    acc.update(
        torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1e8, 0.125], dtype=torch.float64)
    )
    prev_n = acc.token["n"]
    acc.update(torch.tensor([1]), torch.tensor([1]), torch.tensor([0.25], dtype=torch.float64))
    assert acc.token["n"] is prev_n and acc.token["n"].tolist() == [1.0, 2.0]
    assert acc.total[1].item() == pytest.approx(1e8 + 0.375, rel=0, abs=1e-9)

    acc.update(torch.tensor([3]), torch.tensor([2]), torch.tensor([0.5], dtype=torch.float64))
    assert acc.token["n"].tolist() == [1.0, 2.0, 0.0, 1.0]
    assert acc.token["s"].dtype == torch.float64

    # Constant values -> total variance 0 -> _r2 returns 0.0.
    const = ConfoundAccumulator()
    const.update(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([2.0, 2.0, 2.0]))
    assert const._r2(const.token) == 0.0

    # Exact total == 1e-12 boundary returns 0.0; small variance 1e-4 returns non-zero R2.
    edge = ConfoundAccumulator()
    edge.total = torch.tensor([2.0, 0.0, 1e-12], dtype=torch.float64)
    edge.token = {
        "n": torch.tensor([2.0], dtype=torch.float64),
        "s": torch.tensor([0.0], dtype=torch.float64),
    }
    assert edge._r2(edge.token) == 0.0

    small = ConfoundAccumulator()
    small.update(
        torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([0.0, 0.01], dtype=torch.float64)
    )
    assert small._r2(small.token) == pytest.approx(1.0)

    # Clamping at 1.0 when between > total (numerical overshoot).
    over = ConfoundAccumulator()
    over.total = torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64)
    over.token = {
        "n": torch.tensor([1.0, 1.0], dtype=torch.float64),
        "s": torch.tensor([2.0, -2.0], dtype=torch.float64),
    }
    assert over._r2(over.token) == 1.0


def test_finalize_exact_rounding_unseen_positions_and_tokenizers():
    acc = ConfoundAccumulator()
    # 6 frequent tokens with varying counts and means.
    # Position 0 is unseen; position 1 has count 1; position 2 has count 3.
    toks = [1] * 3 + [2] * 4 + [3] * 5 + [4] * 6 + [5] * 7 + [6] * 8 + [7]
    poss = [1] + [2] * 3 + [3] * (len(toks) - 4)
    vals = (
        [0.0, 0.0, 1.0]
        + [0.5, 0.5, 0.5, 1.0]
        + [0.2] * 5
        + [0.8] * 6
        + [0.4] * 7
        + [0.9] * 8
        + [0.7]
    )
    acc.update(
        torch.tensor(toks, dtype=torch.long),
        torch.tensor(poss, dtype=torch.long),
        torch.tensor(vals, dtype=torch.float64),
    )
    tok = FakeTokenizer()
    prof = acc.finalize(tok, min_count=3)
    prof_no_tok = acc.finalize(None, min_count=3)

    by_id = {t.token_id: t for t in prof.trigger_tokens}
    by_id_no = {t.token_id: t for t in prof_no_tok.trigger_tokens}
    assert by_id[1].token == tok.decode([1]) and by_id_no[1].token == "1"
    assert by_id[1].mean_strength == 0.333333
    assert prof.position_means[0] == 0.0
    assert prof.position_means[1] == 0.0
    assert prof.position_means[2] == 0.5
    assert prof.token_r2 == round(acc._r2(acc.token), 6)
    assert prof.position_r2 == round(acc._r2(acc.position), 6)

    # Check exact non-zero position_means[1] with count==1 and position_means[2] with 1/3.
    acc2 = ConfoundAccumulator()
    acc2.update(
        torch.tensor([1, 1, 1, 2], dtype=torch.long),
        torch.tensor([1, 2, 2, 2], dtype=torch.long),
        torch.tensor([0.5, 0.0, 0.0, 1.0], dtype=torch.float64),
    )
    prof2 = acc2.finalize(None, min_count=3)
    assert prof2.position_means == [0.0, 0.5, 0.333333]
    # Exact non-trivial R2 (< 1, > 0) checks every term of _r2.
    n = torch.tensor(vals, dtype=torch.float64)
    total_ss = float(((n - n.mean()) ** 2).sum())
    grp_between = sum(
        (sum(v for t, v in zip(toks, vals, strict=True) if t == tid) ** 2)
        / sum(1 for t in toks if t == tid)
        for tid in set(toks)
    ) - (sum(vals) ** 2) / len(vals)
    assert prof.token_r2 == round(grp_between / total_ss, 6)
    freq_n = torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=torch.float64)
    freq_m = torch.tensor([1 / 3, 0.625, 0.2, 0.8, 0.4, 0.9], dtype=torch.float64)
    assert prof.frequency_correlation == round(spearman(freq_n, freq_m), 6)


def test_baseline_predictions_and_length_helpers_exact_boundaries():
    class SpyTok(FakeTokenizer):
        def __init__(self):
            self.kwargs = []

        def __call__(self, texts, **kwargs):
            self.kwargs.append(kwargs)
            return super().__call__(texts, **kwargs)

    tok = SpyTok()
    trigger_id = tok.encode("b")[0]
    profile = ConfoundProfile(
        token_r2=0.0,
        position_r2=0.0,
        frequency_correlation=0.0,
        min_count=3,
        trigger_tokens=[TokenStat(token="b", token_id=trigger_id, mean_strength=0.5, count=3)],
        position_means=[0.5, 0.5],
    )
    preds = baseline_predictions(profile, tok, ["a", "ab"], threshold=0.5, skip_first=True)
    assert preds == {"token identity": [False, True], "position": [False, True]}
    assert tok.kwargs == [{"return_tensors": "pt"}, {"return_tensors": "pt"}]

    probe = lambda text, active: SimpleNamespace(text=text, expected_active=active)  # noqa: E731
    assert length_ratio([probe("ab", True)], tok, False) is None
    assert length_separation([probe("ab", True)], tok, False) is None
    assert length_separation([probe("ab", False)], tok, False) is None
    assert length_ratio([probe("a", True), probe("abcd", False)], tok, True) == pytest.approx(3.0)
    assert length_warning([probe("ab", True), probe("abc", False)], tok, False) is None
    warn = length_warning([probe("ab", True), probe("abcd", False)], tok, False)
    assert warn == (
        f"The median token lengths of the active and inactive probes differ 2.0×, "
        f"above {LENGTH_RATIO_WARN}×. A rule that reads only probe length may then explain "
        "the probes as well as the hypothesis does, and the review fails a hypothesis that "
        "doesn't beat it."
    )
    sep_warn = length_warning([probe("abc", True), probe("ab", False)], tok, False)
    assert sep_warn == (
        "The length rule 'probe length ≥ 3 tokens' predicts the expected probe labels with 1.00 "
        f"balanced accuracy, at least {LENGTH_SEPARATION_WARN:.2f}. A rule that reads only "
        "probe length may then explain the probes as well as the hypothesis does, and the "
        "review fails a hypothesis that doesn't beat it."
    )
