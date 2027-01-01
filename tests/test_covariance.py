import math

import pytest
import torch
import torch.nn.functional as F

from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.core.stats import (
    EffectiveCounts,
    balanced_accuracy,
    cluster_texts,
    effective_counts,
    expected_false_discoveries,
    p_balanced_above,
    rank_columns,
    spearman,
    spearman_columns,
)
from openinterpretability.harness.hooks import pole_strength
from openinterpretability.harness.readouts.covariance import (
    CovarianceAccumulator,
    PartnerSearch,
    joint_ablation,
)
from openinterpretability.harness.scanning.confounds import (
    ConfoundAccumulator,
    baseline_predictions,
)
from openinterpretability.harness.scanning.scan import (
    Piece,
    TopExamples,
    cut_pieces,
    first_position_share,
    plan_batches,
    scan_neuron,
    settle,
)
from tests.conftest import D_MLP, FakeTokenizer

TEXTS = ["abcde", "hello world", "zzzz", "quoted 'text'", "mixed Case 123", "aaaa bbbb"]


# -- probe statistics ------------------------------------------------------------


def test_near_duplicates_cluster():
    texts = [
        "Many cities, including Paris and Rome, banned cars.",
        "Many cities, including London and Rome, banned cars.",
        "She is as tall as her older brother.",
    ]
    assert cluster_texts(texts, 0.5) == [0, 0, 1]
    counts = effective_counts(texts, [True, False, True], 0.5)
    assert (counts.raw, counts.clusters, counts.passed) == (3, 2, 1.5)
    assert counts.rate == 0.75


def test_effective_counts_shrink_confidence():
    many = EffectiveCounts(raw=10, clusters=10, passed=10)
    clustered = EffectiveCounts(raw=10, clusters=2, passed=2)
    holdouts = EffectiveCounts(raw=5, clusters=5, passed=5)
    assert p_balanced_above(many, holdouts, 0.6) > p_balanced_above(clustered, holdouts, 0.6)
    assert balanced_accuracy(many, EffectiveCounts(0, 0, 0)) == 1.0  # missing side ignored


def test_expected_false_discoveries():
    assert expected_false_discoveries([0.9, 0.95, 0.5]) == pytest.approx(0.65)


# -- covariance --------------------------------------------------------------------


def test_pearson_accumulator_matches_corrcoef():
    torch.manual_seed(0)
    acts = torch.randn(200, 6)
    acts[:, 3] = 2 * acts[:, 0] + 0.1 * torch.randn(200)
    target = acts[:, 0]
    acc = CovarianceAccumulator(6)
    for chunk in torch.split(torch.arange(200), 37):  # streaming, uneven batches
        acc.update(target[chunk], acts[chunk])
    expected = torch.corrcoef(torch.cat([target[None], acts.T]))[0, 1:]
    torch.testing.assert_close(acc.correlations().float(), expected, atol=1e-5, rtol=1e-4)


def test_ranks_average_ties_and_spearman_is_rank_based():
    x = torch.tensor([0.0, 0.0, 3.0, 1.0, 0.0])
    assert rank_columns(x[:, None])[:, 0].tolist() == [1.0, 1.0, 4.0, 3.0, 1.0]
    a = torch.arange(1.0, 21.0)
    assert spearman(a, a**3) == pytest.approx(1.0)  # monotonic, far from linear
    rho = spearman_columns(a, torch.stack([a.exp(), -a], dim=1))
    torch.testing.assert_close(rho, torch.tensor([1.0, -1.0]))


def _planted(n=6000, seed=0):
    """Target fires on ~3% of tokens.

    Neuron 3's positive pole and neuron 4's negative pole fire with it. Neuron 5 has huge
    outliers on the target's three strongest tokens.
    """
    g = torch.Generator().manual_seed(seed)
    acts = torch.randn(n, 8, generator=g) * 0.1
    fires = torch.rand(n, generator=g) < 0.03
    target = torch.where(fires, 1 + torch.rand(n, generator=g).exp(), torch.zeros(n))
    acts[fires, 3] += 2.0
    acts[fires, 4] -= 2.0
    peaks = target.topk(3).indices
    acts[peaks, 5] = 500.0  # "massive activations" on three tokens dominate Pearson
    return target, acts


def test_partner_search_finds_coactivating_poles():
    target, acts = _planted()
    search = PartnerSearch(8, reservoir=4096, top_k=1024)
    for chunk in torch.split(torch.arange(target.numel()), 500):
        search.update(target[chunk], acts[chunk])
    partners = search.partners(exclude=0, active_threshold=0.25 * float(target.max()), k=4)
    top = {(p.neuron_idx, p.pole) for p in partners[:2]}
    assert top == {(3, "positive"), (4, "negative")}
    assert all(p.coactive_tokens > 50 for p in partners[:2])

    outlier = next(
        p
        for p in search.partners(0, 0.25 * float(target.max()), k=16)
        if (p.neuron_idx, p.pole) == (5, "positive")
    )
    # Pearson is inflated by three values; the rank correlation is not...
    assert outlier.pearson > 0.1 and outlier.pearson > 5 * abs(outlier.spearman)
    # ...and a handful of co-active tokens (some by chance) doesn't make it a partner:
    # its lift's lower confidence bound stays below the policy minimum.
    assert outlier.coactivation_lift_lower < ReviewPolicy().min_partner_lift
    assert all(p.coactivation_lift_lower > 10 for p in partners[:2])


def test_reservoir_is_bounded_and_deterministic():
    target, acts = _planted()

    def run():
        search = PartnerSearch(8, reservoir=256, top_k=64, seed=7)
        for chunk in torch.split(torch.arange(target.numel()), 333):
            search.update(target[chunk], acts[chunk])
        return search

    a, b = run(), run()
    assert a.res_target.numel() == 256 and a.top_target.numel() == 64
    assert torch.equal(a.res_target, b.res_target)
    assert a.top_target.min() >= torch.sort(target, descending=True).values[63]


# -- confounds -----------------------------------------------------------------------


def test_token_identity_r2_and_baseline():
    acc = ConfoundAccumulator()
    ids = torch.tensor([1, 2, 3, 1, 2, 3, 1, 2, 3])
    strengths = torch.tensor([5.0, 0.0, 0.0] * 3)  # fires only on token 1
    acc.update(ids, torch.arange(9) % 3, strengths)
    profile = acc.finalize(None, min_count=3)
    assert profile.token_r2 == pytest.approx(1.0)
    assert profile.trigger_tokens[0].token_id == 1
    assert profile.frequency_correlation == 0.0  # all tokens equally frequent

    tok = FakeTokenizer()  # char-level: token id = 1 + ord(ch) % 15
    with_trigger = next(chr(c) for c in range(97, 123) if 1 + c % 15 == 1)
    preds = baseline_predictions(profile, tok, [with_trigger, "b"], threshold=1.0)
    assert preds["token identity"] == [True, False]
    # A unit with a first-token floor isn't read at the first token, nor are its baselines.
    late = baseline_predictions(profile, tok, ["b" + with_trigger, with_trigger + "b"], 1.0, True)
    assert late["token identity"] == [True, False]


def test_scan_gathers_everything(toy_runner):
    scan = scan_neuron(toy_runner, TEXTS, 1, 2, "positive", n_correlated=4)
    assert scan.examples and len(scan.values) == sum(len(t) for t in TEXTS)
    assert len(scan.correlated) == 4 and all(c.neuron_idx != 2 for c in scan.correlated)
    lifts = [c.coactivation_lift_lower for c in scan.correlated]
    assert lifts == sorted(lifts, reverse=True)
    assert 0 <= scan.confounds.token_r2 <= 1 and 0 <= scan.confounds.position_r2 <= 1
    assert len(scan.confounds.position_means) == max(len(t) for t in TEXTS)

    # The reservoir holds every token here, so Spearman equals a direct computation.
    enc = toy_runner.encode(TEXTS)
    _, cache = toy_runner.run_with_cache(enc, [1])
    acts = cache[1][enc["attention_mask"].bool()]
    target = pole_strength(acts[:, 2], "positive")
    top = scan.correlated[0]
    partner = pole_strength(acts[:, top.neuron_idx], top.pole)
    assert top.spearman == pytest.approx(spearman(target, partner), abs=1e-4)

    # The same pass reads the other pole. In the toy model (no attention), it is active on
    # most tokens wherever they are. So it has a first-token floor, and leaves them out.
    other = scan.opposite
    assert not scan.first_token_floor and other.first_token_floor
    first = (enc["attention_mask"].cumsum(1) == 1)[enc["attention_mask"].bool()]
    negative = pole_strength(acts[:, 2], "negative")[~first]
    assert other.pole == "negative" and len(other.values) == len(scan.values) - len(TEXTS)
    assert sorted(other.values) == pytest.approx(sorted(negative.tolist()), abs=1e-5)
    assert other.examples[0].max_activation == pytest.approx(float(negative.max()), abs=1e-5)


def test_windows_cover_each_document_once():
    tok = FakeTokenizer()
    pieces = list(cut_pieces(tok, ["a" * 10, "b" * 3], 4, 3))
    assert [(p.doc, p.start, p.end, p.fresh) for p in pieces] == [
        (0, 0, 4, None), (0, 3, 7, 3), (0, 6, 10, 3), (1, 0, 3, None),
    ]  # fmt: skip
    assert [p.text for p in cut_pieces(tok, ["abc"], None, None)] == ["abc"]
    with pytest.raises(ValueError, match="stride"):
        list(cut_pieces(tok, ["abc"], 4, 5))


def test_windowed_scan_counts_each_token_once(toy_runner):
    texts = ["the quick brown fox jumps over the lazy dog", *TEXTS]
    scan = scan_neuron(toy_runner, texts, 1, 2, "positive", window_tokens=8, stride=5)
    assert len(scan.values) == sum(len(t) for t in texts)
    assert scan.windows == len(list(cut_pieces(toy_runner.tokenizer, texts, 8, 5)))

    # Each window's own tokens, first window whole and later ones by their fresh tail.
    expected = []
    for piece in cut_pieces(toy_runner.tokenizer, texts, 8, 5):
        acts = toy_runner.neuron_activations(piece.text, 1, 2, "positive")[0].tolist()
        expected += acts[-piece.fresh :] if piece.fresh else acts
    assert scan.values == pytest.approx(expected)

    # Examples are windows that re-measure as recorded, and never overlap.
    assert all(len(ex.tokens) <= 8 for ex in scan.examples)
    for ex in scan.examples:
        acts = toy_runner.neuron_activations(ex.text, 1, 2, "positive")[0].tolist()
        assert ex.activations == pytest.approx(acts, abs=1e-5)
    peaks = [ex.max_activation for ex in scan.examples]
    assert peaks == sorted(peaks, reverse=True)

    # One document read in heavily overlapping windows: the examples still don't overlap.
    doc = texts[0]
    scan = scan_neuron(toy_runner, [doc], 1, 2, "positive", window_tokens=8, stride=2)
    assert len(scan.examples) > 1 and sum(len(ex.tokens) for ex in scan.examples) <= len(doc)


def test_batches_fill_a_token_budget_in_order():
    assert plan_batches([5, 3, 4, 10, 2], 15) == [3, 1, 1]  # 3×5; 10 alone; then 2
    assert plan_batches([20, 1], 8) == [1, 1]  # a piece longer than the budget goes alone
    assert plan_batches([], 8) == []


def test_a_scan_does_not_depend_on_its_batches(toy_runner):
    texts = ["the quick brown fox jumps over the lazy dog", *TEXTS]
    one = scan_neuron(toy_runner, texts, 1, 2, "positive", batch_tokens=1)
    many = scan_neuron(toy_runner, texts, 1, 2, "positive", batch_tokens=10_000)
    assert one.values == pytest.approx(many.values, abs=1e-5)
    peaks = [ex.max_activation for ex in many.examples]  # tied peaks may swap texts
    assert [ex.max_activation for ex in one.examples] == pytest.approx(peaks, abs=1e-5)


def test_joint_ablation(toy_runner):
    result = joint_ablation(toy_runner, TEXTS[:3], 1, 2, "positive", partners=[0, 5])
    assert result.partners == [0, 5]
    assert min(result.kl_single, result.kl_partners, result.kl_joint) >= 0
    assert result.kl_joint > 0  # ablating several neurons moves the output
    none = joint_ablation(toy_runner, TEXTS[:3], 1, 2, "positive", partners=[])
    assert none.kl_partners == 0.0 and D_MLP > 2


def test_joint_ablation_records_the_contrast_only_with_partners_and_a_pole_effect(
    toy_runner, monkeypatch
):
    from openinterpretability.harness.readouts import covariance

    result = joint_ablation(toy_runner, TEXTS[:3], 1, 2, "positive", partners=[0, 5])
    assert result.interaction is not None and result.interaction > 0
    assert result.additive_ratio is not None
    none = joint_ablation(toy_runner, TEXTS[:3], 1, 2, "positive", partners=[])
    assert none.interaction is None and none.additive_ratio is None
    contrast = covariance.Contrast()
    contrast.t_norm, contrast.pole_norm, contrast.fisher_ab, contrast.fisher_aa = 1, 2, 3, 4
    kls = {"single": 1e-12, "partners": 0.5, "joint": 0.5}
    monkeypatch.setattr(covariance, "_kl_means", lambda *a: (kls, contrast))
    silent = joint_ablation(toy_runner, TEXTS[:1], 1, 2, "positive", partners=[0])
    assert silent.redundancy_ratio is None  # no pole effect, so nothing to share
    assert silent.interaction is None and silent.additive_ratio is None
    kls["single"] = 0.25
    shared = joint_ablation(toy_runner, TEXTS[:1], 1, 2, "positive", partners=[0])
    assert (shared.interaction, shared.additive_ratio) == (0.5, 2.5)


def _corner_rows(clean, a, b, extra):
    """Log-probabilities of the clean run and the three corners, from logit changes."""
    raw = {"single": clean + a, "partners": clean + b, "joint": clean + a + b + extra}
    return F.log_softmax(clean, -1), {k: F.log_softmax(v, -1) for k, v in raw.items()}


@pytest.mark.parametrize(
    "order", [("single", "partners", "joint"), ("joint", "single", "partners")]
)
def test_contrast_sums_match_the_formulas_across_blocks(order):
    from openinterpretability.harness.patching.joint_contrast import (
        _KL_BLOCK,
        Contrast,
        centred,
        fisher,
    )

    torch.manual_seed(3)
    positions = _KL_BLOCK + 6  # two blocks
    clean, a, b, extra = 0.3 * torch.randn(4, positions, 20)
    clean_lp, rows = _corner_rows(clean, a, b, extra)
    contrast = Contrast()
    for name in order:
        contrast.add(name, rows[name], clean_lp)
    da, db, dj = (centred(rows[n] - clean_lp) for n in ("single", "partners", "joint"))
    p = clean_lp.exp()
    assert contrast.t_norm == pytest.approx(float((dj - da - db).norm(dim=-1).sum()), rel=1e-5)
    assert contrast.pole_norm == pytest.approx(float(da.norm(dim=-1).sum()), rel=1e-5)
    assert contrast.fisher_ab == pytest.approx(float(fisher(p, da, db).sum()), rel=1e-4)
    assert contrast.fisher_aa == pytest.approx(float(fisher(p, da, da).sum()), rel=1e-4)
    assert contrast._rows == {}  # the corners are dropped once added
    twice = Contrast()
    twice.merge(contrast)
    twice.merge(contrast)
    assert twice.t_norm == pytest.approx(2 * contrast.t_norm)
    assert twice.pole_norm == pytest.approx(2 * contrast.pole_norm)
    assert twice.fisher_ab == pytest.approx(2 * contrast.fisher_ab)
    assert twice.fisher_aa == pytest.approx(2 * contrast.fisher_aa)
    assert twice.shares() == pytest.approx(contrast.shares())


def test_contrast_shares_a_small_pole_effect_and_refuses_unequal_corners():
    from openinterpretability.harness.patching.joint_contrast import Contrast

    small = Contrast()
    small.t_norm, small.pole_norm = 0.1, 0.5  # a pole effect under 1 still divides
    assert small.shares() == (pytest.approx(0.2), None)
    from openinterpretability.harness.patching.joint_contrast import _KL_BLOCK

    clean, corner = torch.zeros(_KL_BLOCK + 1, 4), torch.zeros(_KL_BLOCK, 4)
    short = Contrast()
    short.add("single", corner, clean)
    short.add("partners", corner, clean)
    with pytest.raises(ValueError, match="zip"):  # corners one block short of the clean run
        short.add("joint", corner, clean)


def test_contrast_of_effects_that_only_add_is_zero_and_keeps_partial_corners():
    from openinterpretability.harness.patching.joint_contrast import Contrast

    torch.manual_seed(4)
    clean, a, b = 0.3 * torch.randn(3, 5, 12)
    clean_lp, rows = _corner_rows(clean, a, b, torch.zeros(5, 12))
    contrast = Contrast()
    contrast.add("single", rows["single"], clean_lp)
    contrast.add("partners", rows["partners"], clean_lp)
    assert contrast.shares() == (None, None)  # nothing added until the third corner
    assert set(contrast._rows) == {"single", "partners"}
    contrast.add("joint", rows["joint"], clean_lp)
    interaction, additive = contrast.shares()
    assert interaction == pytest.approx(0.0, abs=1e-5)  # log-softmax is a shift per position
    assert additive is not None and math.isfinite(additive)


def test_joint_ablation_one_prompt_at_a_time_matches_a_padded_batch(toy_runner):
    """Running prompts alone gives the KL of one padded batch over its real tokens."""
    import torch.nn.functional as F

    from openinterpretability.harness.hooks import isolate_pole

    prompts, layer, idx, partners = TEXTS[:4], 1, 2, [0, 5]  # lengths 5 to 13
    encoded = toy_runner.encode(prompts)
    mask = encoded["attention_mask"].bool()
    means = toy_runner.run_with_cache(encoded, [layer])[1][layer][mask][:, partners].mean(0)

    def batch_kl(target, others):
        def fn(act):
            act = act.clone()
            if target:
                act[..., idx] -= isolate_pole(act[..., idx], "positive")
            if others:
                act[..., partners] = means
            return act

        clean = F.log_softmax(toy_runner.run_with_interventions(encoded).float(), -1)[mask]
        out = toy_runner.run_with_interventions(encoded, {layer: fn}).float()
        ablated = F.log_softmax(out, -1)[mask]
        return float(F.kl_div(ablated, clean, log_target=True, reduction="batchmean"))

    result = joint_ablation(toy_runner, prompts, layer, idx, "positive", partners)
    assert result.kl_single == pytest.approx(batch_kl(True, False), rel=1e-4, abs=1e-9)
    assert result.kl_partners == pytest.approx(batch_kl(False, True), rel=1e-4, abs=1e-9)
    assert result.kl_joint == pytest.approx(batch_kl(True, True), rel=1e-4, abs=1e-9)


# -- registry-level dependence --------------------------------------------------------


def test_reused_probes_are_not_independent(record):
    from openinterpretability.builder.tree import build_tree, false_discovery
    from tests.test_compiler import experiment

    original = experiment(record, idx=1, status="VERIFIED", counts=(10, 0, 5, 0))
    remeasured = original.model_copy(
        update={
            "verdict": original.verdict.model_copy(
                update={"timestamp": original.verdict.timestamp.replace(hour=18)}
            )
        }
    )
    (model,) = build_tree([original, remeasured], [])
    (neuron,) = model.layers[0].neurons
    reuse = [e for e in neuron.experiments if not e.independent]
    from openinterpretability.builder.wiki import experiment_id

    assert len(reuse) == 1
    assert reuse[0].id == experiment_id(remeasured)
    assert reuse[0].reuses == experiment_id(original)

    fdr = false_discovery([model])
    assert fdr["claims"] == 1  # one claim per neuron pole, however often re-measured
    assert 0 <= fdr["expected_false"] < 0.5


def test_top_examples_rank_by_the_measured_peak():
    top = TopExamples()
    top.add(Piece(0, 0, 1, "abc"), [1, 2, 3], [9.0, 0.5, 0.0])  # high only at the first
    top.add(Piece(1, 0, 1, "def"), [4, 5, 6], [0.0, 0.0, 2.0])
    top.add(Piece(2, 0, 1, "g"), [7], [5.0])  # one token: nothing after the first
    tok = FakeTokenizer()
    peaks = [(e.text, e.max_activation, e.max_token_index) for e in top.top(tok, k=5)]
    assert peaks == [("abc", 9.0, 0), ("g", 5.0, 0), ("def", 2.0, 2)]
    later = [(e.text, e.max_activation, e.max_token_index) for e in top.top(tok, 5, True)]
    assert later == [("def", 2.0, 2), ("abc", 0.5, 1)]


def test_a_first_token_floor_is_judged_over_the_vocabulary(toy_runner):
    def constant(level):
        return lambda inputs: torch.full(inputs["input_ids"].shape, level)

    assert first_position_share(toy_runner, constant(1.0), line=0.5) == 1.0
    assert first_position_share(toy_runner, constant(0.4), line=0.5) == 0.0
    top = TopExamples()
    top.add(Piece(0, 0, 1, "abc"), [1, 2, 3], [9.0, 2.0, 0.0])
    top.add(Piece(1, 0, 1, "de"), [4, 5], [9.0, 1.0])
    values, first = [9.0, 2.0, 0.0, 9.0, 1.0], [True, False, False, True, False]
    # Active at the first position on the whole vocabulary, against the line 2.0 sets.
    examples, kept, floor = settle(toy_runner, constant(1.0), values, first, top, 5)
    assert floor and kept == [2.0, 0.0, 1.0] and examples[0].max_activation == 2.0
    examples, kept, floor = settle(toy_runner, constant(0.1), values, first, top, 5)
    assert not floor and kept == values and examples[0].max_activation == 9.0


def test_a_unit_active_only_at_first_tokens_has_the_floor(toy_runner):
    # After the first token it is 0, so the line comes from the peak with first tokens.
    def constant(level):
        return lambda inputs: torch.full(inputs["input_ids"].shape, level)

    top = TopExamples()
    top.add(Piece(0, 0, 1, "abc"), [1, 2, 3], [0.4, 0.0, 0.0])
    top.add(Piece(1, 0, 1, "de"), [4, 5], [0.3, 0.0])
    values, first = [0.4, 0.0, 0.0, 0.3, 0.0], [True, False, False, True, False]
    examples, kept, floor = settle(toy_runner, constant(0.3), values, first, top, 5)
    assert floor and kept == [0.0, 0.0, 0.0] and examples[0].max_activation == 0.0
    examples, kept, floor = settle(toy_runner, constant(0.05), values, first, top, 5)
    assert not floor and kept == values and examples[0].max_activation == 0.4


def test_scan_stops_on_a_default_on_unit():
    import click

    from openinterpretability.evidence import check_default_on

    check_default_on("u", [1.0] * 4 + [0.0] * 6, 1.0)  # active on 40%: auditable
    with pytest.raises(click.ClickException, match="default-on: it is active on 60%"):
        check_default_on("u", [1.0] * 6 + [0.0] * 4, 1.0)


def test_blocked_log_probs_and_kl_match_the_whole_computation():
    from openinterpretability.harness.readouts.covariance import _KL_BLOCK, _kl_sum, _log_probs

    torch.manual_seed(0)
    a, b = torch.randn(1, 2 * _KL_BLOCK + 5, 50), torch.randn(1, 2 * _KL_BLOCK + 5, 50)
    whole_a, whole_b = F.log_softmax(a, -1)[0], F.log_softmax(b, -1)[0]
    blocked_a, blocked_b = _log_probs(a.clone())[0], _log_probs(b.clone())[0]
    torch.testing.assert_close(blocked_a, whole_a)
    expected = float(F.kl_div(whole_a, whole_b, log_target=True, reduction="sum"))
    assert _kl_sum(blocked_a, blocked_b) == pytest.approx(expected, rel=1e-5)
